from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FaultPattern:
    phrase: str
    category: str
    severity_weight: float
    canonical_label: str


@dataclass(frozen=True, slots=True)
class FaultMatch:
    category: str
    canonical_label: str
    matched_text: str
    start: int
    end: int
    severity_weight: float


@dataclass(slots=True)
class _TrieNode:
    children: dict[str, int] = field(default_factory=dict)
    fail: int = 0
    outputs: list[FaultPattern] = field(default_factory=list)


class FaultTrieMatcher:
    """
    Aho-Corasick Multi-Pattern Automaton for Indian DISCOM & Hinglish maintenance notes.

    Complexity:
      - Build: O(sum(|pattern|))
      - Search: O(L + Z) single pass over text of length L producing Z matches,
        followed by O(Z log Z) non-overlapping longest-span interval resolution.
    """

    def __init__(self, patterns: list[FaultPattern]) -> None:
        self._nodes: list[_TrieNode] = [_TrieNode()]
        self._build_trie(patterns)
        self._build_failure_links()

    def _build_trie(self, patterns: list[FaultPattern]) -> None:
        for pat in patterns:
            phrase = pat.phrase.lower().strip()
            if not phrase:
                continue
            curr = 0
            for ch in phrase:
                nxt = self._nodes[curr].children.get(ch)
                if nxt is None:
                    nxt = len(self._nodes)
                    self._nodes.append(_TrieNode())
                    self._nodes[curr].children[ch] = nxt
                curr = nxt
            self._nodes[curr].outputs.append(pat)

    def _build_failure_links(self) -> None:
        q: deque[int] = deque()
        for child_idx in self._nodes[0].children.values():
            self._nodes[child_idx].fail = 0
            q.append(child_idx)

        while q:
            state = q.popleft()
            for ch, nxt in self._nodes[state].children.items():
                fail_state = self._nodes[state].fail
                while fail_state != 0 and ch not in self._nodes[fail_state].children:
                    fail_state = self._nodes[fail_state].fail
                target_fail = self._nodes[fail_state].children.get(ch, 0)
                self._nodes[nxt].fail = target_fail
                if self._nodes[target_fail].outputs:
                    self._nodes[nxt].outputs.extend(self._nodes[target_fail].outputs)
                q.append(nxt)

    @staticmethod
    def _is_word_boundary(text: str, start: int, end: int) -> bool:
        left_ok = start == 0 or not text[start - 1].isalnum()
        right_ok = end == len(text) or not text[end].isalnum()
        return left_ok and right_ok

    def extract(self, text: str) -> list[FaultMatch]:
        if not text:
            return []
        lowered = text.lower()
        raw_matches: list[FaultMatch] = []
        state = 0

        for idx, ch in enumerate(lowered):
            while state != 0 and ch not in self._nodes[state].children:
                state = self._nodes[state].fail
            state = self._nodes[state].children.get(ch, 0)
            for pat in self._nodes[state].outputs:
                plen = len(pat.phrase.strip())
                start = idx - plen + 1
                end = idx + 1
                if self._is_word_boundary(lowered, start, end):
                    raw_matches.append(
                        FaultMatch(
                            category=pat.category,
                            canonical_label=pat.canonical_label,
                            matched_text=text[start:end],
                            start=start,
                            end=end,
                            severity_weight=pat.severity_weight,
                        )
                    )

        if not raw_matches:
            return []

        # Interval resolution: longest match first, then highest severity, then earliest start
        raw_matches.sort(key=lambda m: (-(m.end - m.start), -m.severity_weight, m.start))
        selected: list[FaultMatch] = []
        occupied: list[tuple[int, int]] = []
        for match in raw_matches:
            if any(not (match.end <= s or match.start >= e) for s, e in occupied):
                continue
            occupied.append((match.start, match.end))
            selected.append(match)

        selected.sort(key=lambda m: m.start)
        return selected
