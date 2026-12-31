from collections import defaultdict, deque
from dataclasses import dataclass
from math import ceil


@dataclass
class GroupRequest:
    ticket: int
    row: dict
    attempt: int
    slot: int | None
    replica: int | None = None
    informative: bool | None = None
    tokens: int = 0
    needed_us: int = 0
    started_us: int = 0
    judged_us: int = 0


class RolloutQueue:
    """All TP ranks apply identical group decisions. Only the owning replica keeps the answers."""

    def __init__(self, questions, strata, draw_row, attempted, rounds, width, capacity, n):
        self.rows = list(questions)
        self.strata = strata
        self.draw_row = draw_row
        self.attempted = attempted
        self.rounds, self.width, self.capacity, self.n = rounds, width, capacity, n
        self.requests = {}
        self.next_ticket = 0
        self.required = {i: self._new(row, 1, i) for i, row in enumerate(questions)}
        self.pending = deque(self.required.values())
        self.pending_retries = deque()
        self.spares = defaultdict(deque)
        self.exhausted = set()
        self.retry_strata = set()
        self.informative = self.tokens = self.extra_tokens = 0
        self.prefetched = self.promoted = self.discarded = self.aborted = 0
        self.retry_delays = []

    def _new(self, row, attempt, slot):
        request = GroupRequest(self.next_ticket, row, attempt, slot)
        self.next_ticket += 1
        self.requests[request.ticket] = request
        return request

    def _draw(self, slot, attempt, owner):
        stratum = self.strata[slot]
        if stratum in self.exhausted:
            return None
        row = self.draw_row(self.rows[slot])
        if row is None:
            self.exhausted.add(stratum)
            return None
        self.attempted.add(row['id'])
        return self._new(row, attempt, owner)

    def _discard(self, request, unused, release_id):
        del self.requests[request.ticket]
        self.extra_tokens += request.tokens
        self.discarded += 1
        self.aborted += int(request.informative is None)
        if release_id:
            self.attempted.remove(request.row['id'])
        unused.append(request)

    def complete(self, events):
        """Apply finished groups in slot order, independent of replica or speculative finish order."""
        accepted, rejected, unused = [], [], []
        finished_slots = []
        for ticket, signal, tokens, start, judged in events:
            request = self.requests[ticket]
            request.informative, request.tokens = bool(signal), tokens
            request.started_us, request.judged_us = start, judged
            self.tokens += tokens
            if request.slot is not None:
                finished_slots.append(request.slot)

        ready = deque(sorted(finished_slots))
        while ready:
            slot = ready.popleft()
            current = self.required[slot]
            stratum = self.strata[slot]
            if current.attempt > 1:
                self.retry_delays.append(max(0, current.started_us - current.needed_us) / 1e6)
            successor = None
            if not current.informative and current.attempt < self.rounds:
                self.retry_strata.add(stratum)
                number = current.attempt + 1
                if self.spares[stratum]:
                    successor = self.spares[stratum].popleft()
                    if successor.attempt != number:
                        # Keep the next shuffled question and sample with the required round's seed.
                        self._discard(successor, unused, release_id=False)
                        successor = self._new(successor.row, number, slot)
                    else:
                        self.promoted += 1
                else:
                    successor = self._draw(slot, number, slot)
            del self.requests[current.ticket]
            if successor is None:
                self.rows[slot] = current.row
                self.informative += int(current.informative)
                del self.required[slot]
                accepted.append((slot, current.ticket))
                continue
            rejected.append(current.ticket)
            successor.slot = slot
            successor.needed_us = max(current.needed_us, current.judged_us)
            self.required[slot] = successor
            if successor.replica is None:
                self.pending_retries.append(successor)
            elif successor.informative is not None:
                # Other invalid groups from this tick get their FIFO draw before this group's next retry.
                ready.append(slot)
        if self.spares:
            eligible = {self.strata[i] for i, req in self.required.items() if req.attempt < self.rounds}
            for stratum in self.spares.keys() - eligible:
                for req in self.spares.pop(stratum):
                    self._discard(req, unused, release_id=True)
        return accepted, rejected, unused

    def dispatch(self, loads):
        """Keep confirmed retries ahead of new questions. Budget lookahead from spare capacity."""
        outgoing = [[] for _ in loads]

        def send(request, replica):
            request.replica = replica
            outgoing[replica].append(request)
            loads[replica] += self.n

        for pending in (self.pending_retries, self.pending):
            while pending:
                replica = min(range(len(loads)), key=loads.__getitem__)
                if loads[replica] >= self.capacity:
                    return outgoing
                send(pending.popleft(), replica)

        if self.width <= 1 or sum(loads) + self.n > self.capacity:
            return outgoing
        by_stratum = defaultdict(list)
        for slot, req in self.required.items():
            if req.attempt < self.rounds:
                by_stratum[self.strata[slot]].append(req)
        for stratum, group in by_stratum.items():
            # A real retry initializes this stratum's shuffle using the existing RNG order.
            if stratum not in self.retry_strata:
                continue
            first = group[0]
            # When slots share a pool, anticipate its next FIFO draw only when their seeds agree.
            if any(req.attempt != first.attempt for req in group):
                continue
            limit = self.width - 1 if len(group) == 1 else 1
            reserved = self.spares[stratum]
            for offset in range(len(reserved) + 1, min(limit, self.rounds - first.attempt) + 1):
                if sum(loads) + self.n > self.capacity:
                    return outgoing
                spare = self._draw(first.slot, first.attempt + offset, None)
                if spare is None:
                    break
                reserved.append(spare)
                self.prefetched += 1
                send(spare, min(range(len(loads)), key=loads.__getitem__))
        return outgoing

    def metrics(self, seconds):
        delays = sorted(self.retry_delays)
        return dict(prompts=len(self.rows), informative=self.informative, seconds=seconds,
                    informative_per_minute=60*self.informative/seconds, generated_tokens=self.tokens,
                    extra_tokens=self.extra_tokens, prefetched_groups=self.prefetched,
                    promoted_groups=self.promoted, discarded_groups=self.discarded, aborted_groups=self.aborted,
                    retries=len(delays), retry_to_start_p50_s=delays[(len(delays)-1)//2] if delays else 0.,
                    retry_to_start_p95_s=delays[ceil(.95*len(delays))-1] if delays else 0.)
