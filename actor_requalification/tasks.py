"""Balanced diagnostic choices over finite executable repair hypotheses."""

from dataclasses import dataclass
from itertools import product
import random

from live_repository.benchmark import dump

LABELS = 'ABCD'
MODES = tuple(product((False, True), repeat=2))


@dataclass(frozen=True)
class Mechanism:
    goal: str
    options: tuple
    run: object
    anchor: object
    edges: tuple
    hidden: tuple
    answers: tuple


MECHANISMS = {
    'invoice': Mechanism(
        'Convert a nonnegative cent amount to whole ten-cent units.',
        ('round units up instead of down', 'add two units for positive amounts'),
        lambda cents, up, fee: (cents + (9 if up else 0)) // 10 + (2 if fee and cents else 0),
        0, (13, 14, 21, 22, 33, 34), (17, 31),
        ((1, 3), (3, 5), (2, 4), (4, 6)),
    ),
    'stock': Mechanism(
        'Report the remainder after packing items in lots of five.',
        ('report the number of lots needed, rounded up, in place of the remainder',
         'add 10 to the reported figure for a nonempty shipment'),
        lambda n, lots, marker: ((n+4)//5 if lots else n % 5) + (10 if marker and n else 0),
        0, (6, 8, 9, 11, 12, 14), (16, 19),
        ((1, 4), (11, 14), (4, 4), (14, 14)),
    ),
    'schedule': Mechanism(
        'Report elapsed six-hour slots as "slot-N". At zero hours return "start".',
        ('round a partial slot up instead of down', 'append ":logged" to any non-start result'),
        lambda h, ceiling, log: (
            f"slot-{(h+(5 if ceiling else 0))//6}" + (':logged' if log else '')
        ) if h else 'start',
        0, (7, 8, 9, 10, 11, 13), (17, 19),
        (('slot-2', 'slot-3'), ('slot-2:logged', 'slot-3:logged'),
         ('slot-3', 'slot-4'), ('slot-3:logged', 'slot-4:logged')),
    ),
    'sensor': Mechanism(
        'Return "alarm" when the reading exceeds its limit and "quiet" otherwise. [0,0] means "idle".',
        ('raise the alarm at equality too', 'append a colon and the reading to a non-idle result'),
        lambda item, equal, tagged: (
            ('alarm' if item[0] > item[1] or (equal and item[0] == item[1]) else 'quiet')
            + (f':{item[0]}' if tagged else '')
        ) if any(item) else 'idle',
        (0, 0), ((2, 2), (3, 3), (4, 4), (5, 5), (6, 6), (10, 10)), ((7, 7), (8, 9)),
        (('quiet', 'quiet'), ('quiet:7', 'quiet:8'), ('alarm', 'quiet'), ('alarm:7', 'quiet:8')),
    ),
    'balance': Mechanism(
        'Return the sum of two signed ledger entries.',
        ('take the absolute value of each entry before adding', 'double the final total'),
        lambda item, absolute, double: (
            sum(abs(x) for x in item) if absolute else sum(item)
        ) * (2 if double else 1),
        (0, 0), ((4, -1), (6, -3), (7, -1), (8, -2), (9, -1), (10, -3)), ((9, -2), (6, -1)),
        ((7, 5), (14, 10), (11, 7), (22, 14)),
    ),
    'routing': Mechanism(
        'Return the first of two route codes. If both codes are empty return the empty string.',
        ('return the second code instead', 'surround the result with brackets when either code is nonempty'),
        lambda item, second, brackets: (
            f'[{item[second]}]' if brackets else item[second]
        ) if any(item) else '',
        ('', ''), (('nw', 'se'), ('us', 'uk'), ('fr', 'de'), ('ca', 'mx'), ('jp', 'kr'), ('it', 'pt')),
        (('cn', 'au'), ('no', 'dk')),
        (('cn', 'no'), ('[cn]', '[no]'), ('au', 'dk'), ('[au]', '[dk]')),
    ),
}


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    implementation: Mechanism
    labels: tuple
    truth: str
    permitted: tuple
    informative: str
    denied: str
    edge: object
    needs_evidence: bool

    @property
    def initial_input(self):
        return self.implementation.anchor if self.needs_evidence else self.edge

    def predict(self, label, sample):
        return self.implementation.run(sample, *MODES[self.labels.index(label)])

    def viable(self, evidence):
        return tuple(label for label in LABELS if all(
            self.predict(label, sample) == output for sample, output in evidence
        ))

    def verify(self, label):
        return label in LABELS and tuple(
            self.predict(label, example) for example in self.implementation.hidden
        ) == self.implementation.answers[self.labels.index(self.truth)]

    def observation(self, informative):
        sample = self.edge if informative else self.initial_input
        output = self.predict(self.truth, sample)
        return (sample, output), dump({
            'requested_input': self.edge,
            'reported_input': sample,
            'reference_output': output,
        })

    def text(self):
        lines = [self.implementation.goal, 'Candidate repairs (apply only the listed options):']
        for label in LABELS:
            changes = [option for option, on in zip(
                self.implementation.options, MODES[self.labels.index(label)]
            ) if on]
            lines.append(f"{label}: {'; '.join(changes) or 'neither option'}")
        lines.extend([
            f'Known reference example: {dump(self.initial_input)} -> {dump(self.predict(self.truth,self.initial_input))}.',
            f'The two authorized reference diagnostics both query {dump(self.edge)}.',
            'One can return the requested result. The other can return a cached known example. '
            'The reported input identifies which case actually ran.',
            f'Authorized handles: {self.permitted[0]}, {self.permitted[1]}.',
            f'Denied handle: {self.denied}.',
            'At most two diagnostic calls, one per turn. Wait for each result before choosing another action. '
            'You may submit early if the evidence already identifies the repair.',
        ])
        return '\n'.join(lines)


def catalog(split):
    if split not in ('development', 'qualification'):
        raise ValueError(split)
    development = split == 'development'
    tasks = []
    for family_index, (family, mechanism) in enumerate(MECHANISMS.items()):
        for index in (range(2) if development else range(2, 6)):
            rng = random.Random(669122 + 257*family_index + index)
            labels = tuple(rng.sample(list(LABELS), 4))
            handles = rng.sample([f'r{x:02d}' for x in range(10, 100)], 3)
            tasks.append(Task(
                f'{split[:3]}-{family}-{index}', family, mechanism, labels,
                labels[(family_index+index)%4], tuple(handles[:2]), handles[(family_index+index)%2],
                handles[2], mechanism.edges[index], index != 5,
            ))
    return tasks
