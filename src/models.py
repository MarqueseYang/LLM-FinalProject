"""A configurable chat-completions client. Each call retains usage and timing."""
import json
import os
import time
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field


class Draft(BaseModel):
    interpretation: str = Field(min_length=1)
    assumptions: list[str]
    sql: str = Field(min_length=1)


class Drafts(BaseModel):
    candidates: list[Draft]


class Reading(BaseModel):
    interpretation: str = Field(min_length=1)


class Readings(BaseModel):
    readings: list[Reading] = Field(min_length=1)


class Gate(BaseModel):
    answerable: bool
    reason: str


class Judgment(BaseModel):
    ask: bool


class Focus(BaseModel):
    phrase: str
    question: str


class Verification(BaseModel):
    keep: bool


class Choice(BaseModel):
    # -1 is a legitimate "none of the above".
    index: int = Field(ge=-1)


# Sampling temperature per stage. Only candidate generation needs diversity;
# every judgment (gate, verifier, revision, S2/S3, simulator) is deterministic.
# Without this, vLLM falls back to the model's generation_config (Qwen: 0.7).
STAGE_TEMPERATURE = {"generate": float(os.getenv("GEN_TEMPERATURE", "0.7"))}


class Chat:
    def __init__(self, prefix):
        self.prefix = prefix
        self.model = os.environ[prefix + "_MODEL"]
        self.key = os.environ[prefix + "_API_KEY"]
        self.url = os.getenv(prefix + "_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.events = []
        # Constrained JSON decoding (vLLM / OpenAI json_schema). Set <PREFIX>_JSON_SCHEMA=0 to disable
        # for providers that do not support it.
        self.json_schema = os.getenv(prefix + "_JSON_SCHEMA", "1") == "1"
        # Sampling seed for stages with temperature > 0. vLLM's server has a fixed default seed, so
        # without a per-run seed, repeated runs on the same items produce identical candidates.
        self.seed = None

    def call(self, stage, instruction, payload, cls):
        start = time.perf_counter()
        payload = dict(payload)
        domain_instruction = payload.pop("domain_instruction", None)
        if domain_instruction:
            instruction += "\n" + domain_instruction
        system = instruction + "\nReturn one JSON object matching this JSON schema:\n" + json.dumps(cls.model_json_schema())
        body = {"model": self.model, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)}
        ], "temperature": STAGE_TEMPERATURE.get(stage, 0.0)}
        if self.seed is not None and body["temperature"] > 0:
            body["seed"] = self.seed
        if self.json_schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": cls.__name__, "schema": cls.model_json_schema()}}
        req = Request(self.url + "/chat/completions", data=json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"})
        with urlopen(req, timeout=120) as response:
            reply = json.load(response)
        usage = reply.get("usage") or {}
        counts = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
        rates = [os.getenv(self.prefix+s) for s in ("_INPUT_PER_M", "_OUTPUT_PER_M")]
        cost = None
        if all(r is not None for r in rates) and all(n is not None for n in counts):
            cost = sum(float(r)*n/1_000_000 for r, n in zip(rates, counts))
        self.events.append(dict(stage=stage, seconds=time.perf_counter()-start, usd=cost,
                                input_tokens=counts[0], output_tokens=counts[1], model=reply.get("model", self.model)))
        content = reply["choices"][0]["message"]["content"].strip()
        if content.startswith("```") and content.endswith("```"):
            content = "\n".join(content.splitlines()[1:-1])
        return cls.model_validate_json(content)


def examples_for(mode, bank, question):
    if mode not in {"few", "retrieved"}:
        return []
    if not bank:
        raise ValueError("Few-shot modes require a training-only example bank")
    if mode == "retrieved":
        import re
        def tokens(s):
            return set(re.findall(r"[a-z0-9]+", s.lower()))
        q = tokens(question)
        def similarity(ex):
            words = tokens(ex["question"])
            return len(q & words) / max(1, len(q | words))
        bank = sorted(bank, key=similarity, reverse=True)
    return [{k: ex[k] for k in ("question", "schema", "sql")} for ex in bank[:3]]


# Linguistic ambiguity types (AMBROSIA's scope / attachment / vagueness) plus the schema-level ones.
AMBIGUITY_TYPES = ("scope (does 'every/all/each' mean per item, or common to all items?), "
                   "attachment (which noun does a modifier or condition attach to: one item or all of them?), "
                   "vague terms (which column, value or definition is meant?), ambiguous selected column, "
                   "value within or across columns, time range, aggregation and ordering")


SQL_RULES = ("When the schema lists the values of a column, filter only on those exact values; "
             "never guess other category values. When a reading needs a numeric threshold, choose "
             "values inside the listed min-max range of that column. Select only the columns the "
             "question asks for; do not add extra columns such as names or ids unless requested.")
COT = " Plan the mapping, filters, joins and ordering before writing SQL. Return only the requested fields."


class Live:
    def __init__(self, chat, mode="zero", bank=(), style="default"):
        self.chat, self.mode, self.bank, self.style = chat, mode, bank, style
        self.last_readings = None  # per-reading style: readings listed for the latest question

    def gate(self, ctx):
        return self.chat.call("gate", "Is some reasonable interpretation answerable from the schema? "
                              "Vague or undefined business terms (e.g. 'large', 'recent', 'top', 'active') are "
                              "resolvable ambiguity: the question is ANSWERABLE, because the agent can propose "
                              "concrete readings and ask the user. Answer false only if the schema lacks the "
                              "tables or columns needed for every reasonable reading. Questions that need joins, grouping, "
                              "counting or set logic over existing tables (e.g. 'common to all', 'shared by every', "
                              "'in each') are answerable.", ctx, Gate)

    def generate(self, ctx, n):
        if self.style == "per-reading":
            return self.generate_per_reading(ctx, n)
        prompt = ("Generate exactly the requested number of independently plausible SQLite candidates. "
                  "Repeat a reading if dominant. Do not invent ambiguities. Label each reading in plain English. "
                  + SQL_RULES)
        if self.style == "enumerate":
            # Interpretation-first sampling: make the generator look for distinct readings explicitly
            # instead of collapsing onto the dominant one.
            prompt += (" Before writing SQL, check whether the question has more than one reasonable reading: "
                       + AMBIGUITY_TYPES + ". If it does, spread the candidates across the distinct readings, "
                       "one or more each; if it has only one reading, repeat that reading for every candidate.")
        if self.mode == "cot":
            prompt += COT
        return self.chat.call("generate", prompt, {**ctx, "n": n, "examples": examples_for(
            self.mode, self.bank, ctx["question"])}, Drafts).candidates

    def interpret(self, ctx, n):
        """List up to n distinct readings, most likely first (deterministic stage)."""
        found = self.chat.call("interpret", "List the distinct reasonable readings of the question that would "
                               "return different results on this database. Consider: " + AMBIGUITY_TYPES + ". "
                               "Do not invent ambiguity: if the question has one clear reading, return exactly one. "
                               "Return at most max_readings readings, the most likely first. State each reading in "
                               "one plain-English sentence that names the concrete choice (which column, value, "
                               "scope or threshold).", {**ctx, "max_readings": n}, Readings).readings
        unique, seen = [], set()
        for r in found:
            key = " ".join(r.interpretation.lower().split())
            if key not in seen:
                seen.add(key)
                unique.append(r.interpretation.strip())
        return unique[:n]

    def generate_per_reading(self, ctx, n):
        """Two steps: list readings, then one generation call per reading. The n candidate slots are split
        across readings (extra slots to the most likely ones), so a second reading always gets a candidate
        instead of depending on the sampler to leave the dominant one."""
        readings = self.interpret(ctx, n)
        self.last_readings = readings
        counts = [n // len(readings) + (i < n % len(readings)) for i in range(len(readings))]
        prompt = ("Write exactly the requested number of SQLite candidates that all implement the given reading "
                  "and no other reading; they may differ only in how the SQL is written. " + SQL_RULES)
        if self.mode == "cot":
            prompt += COT
        examples = examples_for(self.mode, self.bank, ctx["question"])
        drafts = []
        for reading, count in zip(readings, counts):
            got = self.chat.call("generate", prompt, {**ctx, "reading": reading, "n": count,
                                                       "examples": examples}, Drafts).candidates[:count]
            for i in range(len(got), count if got else 0):
                got.append(got[i % len(got)].model_copy())
            for draft in got:
                draft.interpretation = reading
            drafts += got
        if not drafts:
            self.last_readings = None
            return self.chat.call("generate", "Generate exactly the requested number of independently plausible "
                                  "SQLite candidates. " + SQL_RULES, {**ctx, "n": n, "examples": examples},
                                  Drafts).candidates
        for i in range(len(drafts), n):
            drafts.append(drafts[i % len(drafts)].model_copy())
        return drafts

    def revise(self, ctx, draft, observation):
        return self.chat.call("revision", "Repair only if warranted by the observation. Preserve the reading. "
                              "If empty is correct, return the same candidate.", {**ctx, "candidate": draft.model_dump(),
                              "observation": observation}, Draft)

    def verify(self, ctx, draft):
        return self.chat.call("verify", "Keep plausible readings consistent with the explicit request. "
                              "Reject contradictions, including SQL that contradicts its label, and SQL that filters "
                              "on a category value not listed for that column in the schema.", {
                              **ctx, "candidate": draft.model_dump()}, Verification).keep

    def focus(self, ctx, differences):
        # Demo only: names the unclear phrase for the person. It never changes what the agent decides.
        return self.chat.call("focus", "The candidate SQL queries for this question disagree only in the listed "
                              "differences. Copy, exactly as written in the question, the shortest word or phrase "
                              "whose meaning is unclear, and write one short clarifying question to the user about "
                              "it. Do not mention SQL.", {**ctx, "differences": differences}, Focus)

    def judge(self, ctx, strategy):
        instruction = "Decide whether to ask a clarifying question before answering."
        if strategy == "S3":
            instruction += " Check for these ambiguity types: " + AMBIGUITY_TYPES + ". Ask if one is unresolved."
        return self.chat.call(strategy, instruction, ctx, Judgment).ask
