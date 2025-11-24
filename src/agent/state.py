from enum import StrEnum
from typing import List, Tuple
import json
import re

from transformers import AutoTokenizer

class BlockType(StrEnum):
    INSTRUCTION = "instruction"
    THINK = "think"
    SCRIPT = "script"
    SEARCH = "search"
    SELECT = "select"
    TARGET = "target"
    RESULT = "result"

class Block:
    def __init__(
        self,
        kind: BlockType,
        text: str,
        to_continue=False
    ):
        self.kind = kind
        self.text = text
        self.to_continue=to_continue

    def dump(self):
        """
        Render block according to kind and status
        """
        if self.kind == BlockType.THINK:
            str_kind = str(self.kind)
            if self.to_continue:
                return f"\n<{str_kind}>{self.text}"
            else:
                return f"\n<{str_kind}>{self.text}</{str_kind}>"
        elif self.kind == BlockType.SCRIPT:
            return f"\n\\box{{{self.text}}}"
        return self.text

    def resume(self, text: str="", to_continue=False):
        """
        Close to_continue block status
        """
        self.text += text
        self.to_continue = to_continue
    
    def __str__(self):
        return f"Kind:{str(self.kind)}\nTo continue: {self.to_continue}\nText:\n{self.text}"

class StateError(Exception):
    pass

def levenshtein_distance(a, b):
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        for j in range(m + 1):
            if i == 0:
                dp[i][j] = j
            elif j == 0:
                dp[i][j] = i
            elif a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    return dp[n][m]

class State:
    def __init__(self, instruction: str):
        self.blocks = [Block(BlockType.INSTRUCTION, instruction)]
    
    @staticmethod
    def parse_output(output: str) -> List[Block]:
        """
        Extracts:
        - <think>...</think> blocks
        - <script>...</script> script blocks
        - <result>...</result> result blocks
        - <search>...</search> search blocks
        - <select>...</select> select blocks (only in synthetic reasoning trace)
        - <target>...</target> search blocks
        """

        token_pattern = []

        # well formed block
        for b in BlockType:
            pattern = f"<{b.value}>(?P<{b.name}>.*?)</{b.value}>"
            token_pattern.append(pattern)

        # implicit close
        for b in BlockType:
            pattern = f"(?P<{b.name}_close></{b.value}>)"
            token_pattern.append(pattern)

        token_pattern = re.compile("|".join(token_pattern), flags=re.DOTALL)
        blocks: List[Block] = []
        pos = 0                          # current scan position

        for m in token_pattern.finditer(output):
            start, end = m.span()
            preceding = output[pos:start].strip()

            for b in BlockType:
                content = m.group(b.name)
                if content:
                    blocks.append(Block(b, content.strip()))

                content_close = m.group(b.name + '_close')
                if content_close and preceding:
                    blocks.append(Block(b, preceding.strip()))
            pos = end
        return blocks

    @classmethod
    def extract_target(cls, output: str) -> List[Tuple[str, List[str]]]:
        """
        Extract steps and dependencies
        """
        blocks = cls.parse_output(output)
        result = []
        dependencies = []
        for block in blocks:
            if block.kind == BlockType.SCRIPT:
                result.append((block.text, dependencies))
                dependencies = []
            if block.kind == BlockType.TARGET:
                dependencies.append(block.text)
        return result

    @staticmethod
    def compare_repair_target(target_0, target_1, tolerance=3) -> bool:
        """
        Compare targets.
        if discrepancy, use target_0 as reference.
        """
        accumulative_0 = set()
        accumulative_1 = set()

        if len(target_0) != len(target_1):
            return False
        for (tac_0, deps_0), (tac_1, deps_1) in zip(target_0, target_1):          
            accumulative_0 = accumulative_0 | set(deps_0)
            accumulative_1 = accumulative_1 | set(deps_1)
            if accumulative_0 != accumulative_1:
                return False
            if tac_0 != tac_1 and tolerance < levenshtein_distance(tac_0, tac_1):
                return False
        
        for idx in range(len(target_0)):
            target_1[idx] = target_0[idx][0], target_1[idx][1]
        return True
    
    def update(self, new_blocks: List[Block]):
        """
        Update old block/Append new blocks
        """
        if self.blocks and self.blocks[-1].to_continue:
            if self.blocks[-1].kind != new_blocks[0].kind:
                raise StateError("First generated block does not continue last block as required.")
            self.blocks[-1].resume(new_blocks[0].text, to_continue=False)
            new_blocks = new_blocks[1:]
        self.blocks += new_blocks

    def amend_last_block(self, text: str, to_continue: bool=True):
        """
        Append text to last block, by default, change last state into a partial block that need to be completed.
        """
        self.blocks[-1].resume(text, to_continue=to_continue)

    def add_block(self, kind: BlockType, text: str, to_continue=False):
        """
        Add a block to the current state
        """
        self.blocks += [Block(kind, text, to_continue=to_continue)]

    def rollback_before(self, block: Block):
        """
        Remove everything after the given block (included).
        """

        for i in range(len(self.blocks) - 1, -1, -1):
            if self.blocks[i] == block:
                self.blocks = self.blocks[: i]
                return
        raise StateError("Block not Found")

    def dump_messages(self):
        """
        Fold blocks into role-based message list
        """
        messages = []
        prev_role = ""
        for block in self.blocks:
            role = "user" if block.kind == BlockType.INSTRUCTION else "assistant"

            if role != prev_role:
                messages.append({"role": role, "content": block.dump()})
            else:
                messages[-1]["content"] += block.dump()

            prev_role = role
        return messages

    def dump_prompt(self, tokenizer: AutoTokenizer):
        """
        Fold blocks into a prompt
        """
        messages = self.dump_messages()
        if not messages:
            raise StateError('No blocks found in current state')
        if messages[-1]['role'] == 'assistant':
            prompt_text = tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True
            )
            prompt_text += messages[-1]['content']
        else:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
        return prompt_text

    def __str__(self):
        output = ""
        for k, block in enumerate(self.blocks, 1):
            output += f"{k}th Block:\n" + str(block) + "\n\n"
        return output[:-2]


if __name__ == "__main__":
    data_path = "test/mathcomp.algebra.spectral.invmx_unitary.jsonfail_1"
    with open(data_path, 'r') as file:
        entry = json.load(file)
    
    content = entry['reasoning']['content']
    output_target = State.extract_target(content)

    output_target[0] = output_target[0][0] + 'ABC', output_target[0][1]
    def gather_dep(dep):
        result = f"""   - Target: {dep['signature']}
            {dep['informal_statement']}
            - Search Context (Distractors):"""
        for distractor in dep['neighbors']:
            result += f"""
                {distractor['signature']}
                {distractor['informal_description']}\n"""
        return result

    def gather_step(step, num):
        target = []
        result = f"""STEP {num}
    - Tactic: {step['tactic']}
    - Required Premise:
    """
        for dep in step['dependencies']:
            result += gather_dep(dep)
            target.append(dep['name'][-1])
        goals = '\n'.join(step['goals_out'])
        if goals:
            result += f"New Goal: {goals}"
        else:
            result += "End of Proof."
        return result, target
    
    def target_theorem(theorem):
        target = []
        for k, step in enumerate(theorem['steps']):
            _, subtarget = gather_step(step, num=k)
            target.append((step['tactic'], subtarget))
        return target

    target = target_theorem(entry)
    print(State.compare_repair_target(target, output_target))
