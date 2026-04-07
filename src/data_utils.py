import random
from dataclasses import dataclass


@dataclass
class AdditionExample:
    a: int
    b: int
    result: int
    num_digits: int
    num_carries: int
    carry_positions: list[int]  # 0=ones, 1=tens, ...
    category: str  # "no_carry", "single_carry", "multi_carry", "carry_chain"

    @property
    def prompt(self) -> str:
        return f"{self.a} + {self.b} ="

    @property
    def answer(self) -> str:
        return f" {self.result}"


@dataclass
class CounterfactualPair:
    clean: AdditionExample  # no-carry or fewer carries
    corrupt: AdditionExample  # with carry or more carries
    scenario: str  # "noising" or "denoising"


def compute_carries(a: int, b: int) -> list[int]:
    positions = []
    carry = 0
    pos = 0
    while a > 0 or b > 0 or carry > 0:
        da = a % 10
        db = b % 10
        s = da + db + carry
        if s >= 10:
            positions.append(pos)
            carry = 1
        else:
            carry = 0
        a //= 10
        b //= 10
        pos += 1
    return positions


def classify_carry(carries: list[int]) -> str:
    if len(carries) == 0:
        return "no_carry"
    if len(carries) == 1:
        return "single_carry"
    consecutive = all(carries[i+1] - carries[i] == 1 for i in range(len(carries) - 1))
    if consecutive and len(carries) >= 2:
        return "carry_chain"
    return "multi_carry"


def make_example(a: int, b: int) -> AdditionExample:
    result = a + b
    carries = compute_carries(a, b)
    num_digits = max(len(str(a)), len(str(b)))
    return AdditionExample(
        a=a, b=b, result=result, num_digits=num_digits,
        num_carries=len(carries), carry_positions=carries,
        category=classify_carry(carries),
    )


def generate_no_carry_pair(num_digits: int, rng: random.Random) -> tuple[int, int]:
    while True:
        a = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        b = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        if not compute_carries(a, b):
            return a, b


def generate_carry_pair(num_digits: int, min_carries: int, rng: random.Random) -> tuple[int, int]:
    for _ in range(10000):
        a = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        b = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        carries = compute_carries(a, b)
        if len(carries) >= min_carries:
            return a, b
    raise ValueError(f"Could not generate pair with {min_carries}+ carries in {num_digits} digits")


def generate_carry_chain_pair(num_digits: int, chain_len: int, rng: random.Random) -> tuple[int, int]:
    for _ in range(10000):
        a = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        b = rng.randint(10**(num_digits-1), 10**num_digits - 1)
        carries = compute_carries(a, b)
        if len(carries) >= chain_len:
            consecutive = all(carries[i+1] - carries[i] == 1 for i in range(len(carries) - 1))
            if consecutive:
                return a, b
    # fallback: construct explicitly
    a = int("9" * chain_len + "0" * (num_digits - chain_len))
    b = int("1" + "0" * (num_digits - 1))
    return a, b


def generate_eval_dataset(
    n_per_category: int = 50,
    digit_range: tuple[int, int] = (2, 5),
    seed: int = 42,
) -> list[AdditionExample]:
    rng = random.Random(seed)
    examples = []
    for nd in range(digit_range[0], digit_range[1] + 1):
        for _ in range(n_per_category):
            a, b = generate_no_carry_pair(nd, rng)
            examples.append(make_example(a, b))
        for _ in range(n_per_category):
            a, b = generate_carry_pair(nd, 1, rng)
            ex = make_example(a, b)
            if ex.category == "single_carry":
                examples.append(ex)
        for _ in range(n_per_category):
            try:
                a, b = generate_carry_pair(nd, 2, rng)
                examples.append(make_example(a, b))
            except ValueError:
                pass
        for _ in range(n_per_category // 2):
            try:
                a, b = generate_carry_chain_pair(nd, min(nd, 2), rng)
                examples.append(make_example(a, b))
            except ValueError:
                pass
    return examples


def generate_counterfactual_pairs(
    n_pairs: int = 100,
    num_digits: int = 3,
    seed: int = 123,
) -> list[CounterfactualPair]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(n_pairs):
        try:
            a_clean, b_clean = generate_no_carry_pair(num_digits, rng)
            a_corrupt, b_corrupt = generate_carry_pair(num_digits, 1, rng)
            clean = make_example(a_clean, b_clean)
            corrupt = make_example(a_corrupt, b_corrupt)
            pairs.append(CounterfactualPair(
                clean=clean, corrupt=corrupt, scenario="noising"
            ))
            pairs.append(CounterfactualPair(
                clean=corrupt, corrupt=clean, scenario="denoising"
            ))
        except ValueError:
            continue
    return pairs
