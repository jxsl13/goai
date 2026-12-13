"""Deterministic chat payloads for the OpenAI-compatible serving comparison."""

from dataclasses import dataclass, field

WORKLOADS = ("short", "agent", "long", "mixed", "structured", "mixed-samplers")
CONTEXT_TEXT = (
    "A regional library network exchanges books, magazines, and teaching kits. "
    "Analysts record circulation, delivery time, travel distance, and the number "
    "of library visits. They compare two routes and report their observations "
    "each week. Branches keep a copy of the transfer log so staff can check "
    "delivery dates and plan their collections. "
)
INSTRUCTIONS = (
    "Use the supplied text when answering. Explain your reasoning in a few "
    "sentences and separate findings from suggestions. "
)


@dataclass
class Job:
    messages: list[dict]
    outputs: list[int]
    structured: bool = False
    options: dict = field(default_factory=dict)


class Workloads:
    def __init__(self, tokenizer, agent_prefix: int):
        self.tokenizer = tokenizer
        self.agent_prefix = agent_prefix
        self.words = tokenizer.encode(CONTEXT_TEXT * 2048, add_special_tokens=False)
        self.shared = self.text(agent_prefix)
        # Reuse the text for each nominal length. Only the request question
        # varies so that tools can deliberately exercise shared-prefix reuse.
        self.padded = {}

    def text(self, n: int) -> str:
        return self.tokenizer.decode(self.words[:n], skip_special_tokens=False)

    def sized(self, length: int, question: str) -> list[dict]:
        key = (length, question)
        if key in self.padded:
            return [self.padded[key].copy()]
        padding = max(0, length - 32)
        # Include the render overhead when sizing a prompt. Actual per-engine
        # usage is recorded because special-token policies can still differ.
        best = None
        for _ in range(5):
            item = {"role": "user", "content": self.text(padding) + "\n" + question}
            ids = self.tokenizer.apply_chat_template(
                [item], tokenize=True, add_generation_prompt=True,
                return_dict=False, enable_thinking=False,
            )
            delta = length - len(ids)
            if best is None or abs(delta) < best[0]:
                best = (abs(delta), item)
            if delta == 0:
                break
            padding = max(0, padding + delta)
        self.padded[key] = best[1]
        return [best[1].copy()]

    def jobs(self, workload: str, count: int) -> list[Job]:
        jobs = []
        outliers = (count // 3, 2 * count // 3)
        if workload == "mixed" and count < 3:
            raise ValueError("the mixed workload needs at least three jobs")
        for i in range(count):
            if workload == "mixed-samplers":
                structured = i % 3 == 0
                options = {"temperature": 0.8, "top_p": 0.9, "seed": 1864+i} if i % 3 == 2 else {}
                if structured:
                    question = f'Case {i}. Return a brief JSON object with keys "finding" and "measurement".'
                else:
                    question = f"Case {i}. Explain one measurable change in three concise sentences."
                jobs.append(Job(self.sized(128, question), [96], structured, options))
                continue
            if workload == "agent":
                jobs.append(Job([
                    {"role": "system", "content": INSTRUCTIONS + self.shared},
                    {"role": "user", "content": f"Case {i}. Summarize the trade-offs in this report."},
                ], [200, 200, 200]))
                continue
            if workload in ("long", "mixed") and (workload == "long" or i in outliers):
                size, output = 8192, 32
                question = f"Case {i}. Identify the two most important measurements."
            elif workload == "structured":
                size, output = 128, 128
                question = f'Case {i}. Return a JSON object with keys "finding" and "measurement".'
            else:
                size, output = 128, 256
                question = f"Case {i}. Describe three improvements and explain their trade-offs."
            jobs.append(Job(self.sized(size, question), [output], workload == "structured"))
        return jobs


FOLLOW_UPS = [
    "Which recommendation would you prioritize, and why?",
    "Summarize how you would measure the effect after one month.",
]
