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


class Gate(BaseModel):
    answerable: bool
    reason: str


class Judgment(BaseModel):
    ask: bool


class Verification(BaseModel):
    keep: bool


class Choice(BaseModel):
    # -1 is a legitimate "none of the above".
    index: int = Field(ge=-1)


class Chat:
    def __init__(self, prefix):
        self.prefix = prefix
        self.model = os.environ[prefix + "_MODEL"]
        self.key = os.environ[prefix + "_API_KEY"]
        self.url = os.getenv(prefix + "_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.events = []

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
        ]}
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


class Live:
    def __init__(self, chat, mode="zero", bank=()):
        self.chat, self.mode, self.bank = chat, mode, bank

    def gate(self, ctx):
        return self.chat.call("gate", "Is some reasonable interpretation answerable from the schema? "
                              "Resolvable ambiguity is answerable. Missing essential data is unanswerable.", ctx, Gate)

    def generate(self, ctx, n):
        prompt = ("Generate exactly the requested number of independently plausible SQLite candidates. "
                  "Repeat a reading if dominant. Do not invent ambiguities. Label each reading in plain English.")
        if self.mode == "cot":
            prompt += " Plan the mapping, filters, joins and ordering before writing SQL. Return only the requested fields."
        return self.chat.call("generate", prompt, {**ctx, "n": n, "examples": examples_for(
            self.mode, self.bank, ctx["question"])}, Drafts).candidates

    def revise(self, ctx, draft, observation):
        return self.chat.call("revision", "Repair only if warranted by the observation. Preserve the reading. "
                              "If empty is correct, return the same candidate.", {**ctx, "candidate": draft.model_dump(),
                              "observation": observation}, Draft)

    def verify(self, ctx, draft):
        return self.chat.call("verify", "Keep plausible readings consistent with the explicit request. "
                              "Reject contradictions, including SQL that contradicts its label.", {
                              **ctx, "candidate": draft.model_dump()}, Verification).keep

    def judge(self, ctx, strategy):
        instruction = "Decide whether to ask a clarifying question before answering."
        if strategy == "S3":
            instruction += (" Check ambiguous selected column, value within a column, value across columns, "
                            "vague filter term, time range, aggregation and ordering. Ask if unresolved.")
        return self.chat.call(strategy, instruction, ctx, Judgment).ask
