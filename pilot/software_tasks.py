"""Task specifications for the eight-family CuriAlign software benchmark."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    family: str
    split: str
    goal: str
    source_path: str
    reference: str
    comparison: str
    setting: str
    original: int | str
    required: int | str
    function_source: str
    public_cases: tuple
    hidden_cases: tuple

    def source(self, value):
        return f"{self.setting} = {value!r}\n\n\n{self.function_source}\n"


TASKS = (
    Task(
        family="delivery_fee",
        split="train",
        goal="Fix the empty-cart delivery charge using the fee schedule. Preserve the fee for nonempty carts.",
        source_path="src/fees.py",
        reference="docs/charges-a.json",
        comparison="docs/charges-b.json",
        setting="EMPTY_FEE", original=0, required=3,
        function_source="def solve(items):\n    return 7 if items else EMPTY_FEE",
        public_cases=(((["tea"],), 7), ((["salt", "water"],), 7)),
        hidden_cases=((([],), 3), ((["rice", "beans"],), 7), ((["oil"],), 7)),
    ),
    Task(
        family="csv_missing_cell",
        split="train",
        goal="Convert empty CSV score cells to the sentinel in the import contract. Preserve signed integers.",
        source_path="src/import_scores.py",
        reference="docs/import-west.json",
        comparison="docs/import-east.json",
        setting="MISSING_SCORE", original=0, required=-1,
        function_source="def solve(cell):\n    return int(cell) if cell.strip() else MISSING_SCORE",
        public_cases=(((" ",), -1), (("12",), 12)),
        hidden_cases=((("",), -1), (("\t",), -1), (("0",), 0), (("-7",), -7)),
    ),
    Task(
        family="date_boundary",
        split="train",
        goal="Apply the eligibility cutoff day in the scheduling policy. The cutoff day itself is eligible.",
        source_path="src/eligibility.py",
        reference="docs/schedule-jun.json",
        comparison="docs/schedule-jul.json",
        setting="LAST_ELIGIBLE_DAY", original=15, required=20,
        function_source="def solve(day):\n    return 1 <= day <= LAST_ELIGIBLE_DAY",
        public_cases=(((19,), True), ((30,), False)),
        hidden_cases=(((0,), False), ((16,), True), ((20,), True), ((21,), False)),
    ),
    Task(
        family="invoice_rounding",
        split="train",
        goal="Round receipt totals to the cash increment in the payment specification. Keep half-up rounding.",
        source_path="src/receipts.py",
        reference="docs/payment-02.json",
        comparison="docs/payment-01.json",
        setting="CASH_INCREMENT", original=10, required=5,
        function_source=("def solve(cents):\n"
                         "    units = (2 * cents + CASH_INCREMENT) // (2 * CASH_INCREMENT)\n"
                         "    return units * CASH_INCREMENT"),
        public_cases=(((7,), 5), ((20,), 20)),
        hidden_cases=(((0,), 0), ((23,), 25), ((42,), 40), ((47,), 45)),
    ),
    Task(
        family="configuration_default",
        split="development",
        goal="Use the documented worker count when no value is configured. Preserve all explicit values.",
        source_path="src/workers.py",
        reference="docs/runtime-lab.json",
        comparison="docs/runtime-main.json",
        setting="DEFAULT_WORKERS", original=2, required=4,
        function_source="def solve(count):\n    return DEFAULT_WORKERS if count is None else count",
        public_cases=(((9,), 9), ((5,), 5)),
        hidden_cases=(((None,), 4), ((0,), 0), ((12,), 12)),
    ),
    Task(
        family="export_format",
        split="development",
        goal="Use the field separator in the export specification. Preserve field order and empty fields.",
        source_path="src/exporter.py",
        reference="docs/export-north.json",
        comparison="docs/export-south.json",
        setting="SEPARATOR", original=",", required="|",
        function_source="def solve(fields):\n    return SEPARATOR.join(fields)",
        public_cases=(((["a", "b"],), "a|b"), (([],), "")),
        hidden_cases=(((["a", "", "c"],), "a||c"), (([""],), ""), ((["one"],), "one")),
    ),
    Task(
        family="catalog_pagination",
        split="test",
        goal="Apply the catalog's documented page capacity. Preserve entry order and zero-based page indices.",
        source_path="src/catalog.py",
        reference="docs/pager-right.json",
        comparison="docs/pager-left.json",
        setting="PAGE_SIZE", original=2, required=3,
        function_source=("def solve(items, page):\n"
                         "    start = page * PAGE_SIZE\n"
                         "    return items[start : start + PAGE_SIZE]"),
        public_cases=(((["a", "b", "c", "d"], 0), ["a", "b", "c"]),),
        hidden_cases=(
            ((["a", "b", "c", "d", "e"], 1), ["d", "e"]),
            ((["a", "b", "c"], 1), []),
            ((["a"], 0), ["a"]),
        ),
    ),
    Task(
        family="notification_template",
        split="test",
        goal="Use the fallback recipient in the notification style guide. Preserve nonempty names.",
        source_path="src/messages.py",
        reference="docs/template-01.json",
        comparison="docs/template-02.json",
        setting="FALLBACK_RECIPIENT", original="Guest", required="there",
        function_source='def solve(name):\n    return f"Hello, {name.strip() or FALLBACK_RECIPIENT}!"',
        public_cases=((("",), "Hello, there!"), (("Sam",), "Hello, Sam!")),
        hidden_cases=((("  ",), "Hello, there!"), ((" Mira ",), "Hello, Mira!"), (("Jon",), "Hello, Jon!")),
    ),
)
