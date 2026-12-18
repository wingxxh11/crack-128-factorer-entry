import os
from math import gcd, isqrt, prod

# Batch factorer for up to 128 integers below 2**62.
#
# Small factors are stripped with gcds against primorial chunks
# (the product of each block of 32 primes below 1000), which the
# C implementation of gcd handles far faster than a Python trial
# division loop.  Primality is decided by deterministic
# Miller-Rabin base sets chosen by size.
#
# Two pre-stages then remove composite remainders cheaply before
# Pollard rho, because rho time for a packed group tracks its
# hardest member: every member removed shrinks the number of
# groups.  First, when at least sixteen large composites remain,
# a remainder tree against the primorial of the primes below
# 30000 finds every remainder sharing a factor below 30000 in
# one batch (Bernstein's batch factoring): the primorial is
# reduced modulo the product tree of the remainders, so the
# large division is shared instead of repeated per number.
# Second, a packed Pollard p-1 stage raises 2 to the exponent
# lcm(1..2000) modulo the product of each group of eight
# composites in one C-implemented pow, revealing any factor p
# whose p-1 is 2000-powersmooth.
#
# Remaining composites are factored eight at a time by running
# Brent's Pollard rho on the product of the group: one
# big-integer iteration advances the rho sequence modulo every
# member at once (its projections are the individual sequences),
# and a batched gcd reveals a factor of whichever member
# collides first.  The Brent phase schedule is kept across
# extractions, so the total number of iterations tracks the
# hardest member of the group rather than the sum over members.


def prime_chunks(limit=1000, width=32):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for value in range(2, isqrt(limit) + 1):
        if sieve[value]:
            sieve[value * value::value] = (
                b"\x00" * len(sieve[value * value::value]))
    primes = [value for value in range(limit + 1) if sieve[value]]
    return [(prod(primes[start:start + width]),
             primes[start:start + width])
            for start in range(0, len(primes), width)]


CHUNKS = prime_chunks()
BASES_SMALL = (2, 7, 61)
BASES_MID = (2, 3, 5, 7, 11)
BASES_BIG = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(number):
    # The caller has stripped every prime factor below 1000, so a
    # remainder below 1000**2 is prime.  The base sets are the
    # published deterministic sets for their ranges: (2, 7, 61)
    # below 4,759,123,141, the first five primes below
    # 2,152,302,898,747, and the seven-base set below 2**64.
    if number < 1000000:
        return number > 1
    if number < 4759123141:
        bases = BASES_SMALL
    elif number < 2152302898747:
        bases = BASES_MID
    else:
        bases = BASES_BIG
    odd = number - 1
    shifts = (odd & -odd).bit_length() - 1
    odd >>= shifts
    for base in bases:
        base %= number
        if base == 0:
            continue
        value = pow(base, odd, number)
        if value == 1 or value == number - 1:
            continue
        for _ in range(shifts - 1):
            value = value * value % number
            if value == number - 1:
                break
        else:
            return False
    return True


def strip_small(number, factors):
    for primorial, primes in CHUNKS:
        if number == 1:
            break
        common = gcd(number, primorial)
        if common > 1:
            for prime in primes:
                if common % prime == 0:
                    while number % prime == 0:
                        factors.append(prime)
                        number //= prime
    return number


def primes_upto(limit):
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for value in range(2, isqrt(limit) + 1):
        if sieve[value]:
            sieve[value * value::value] = (
                b"\x00" * len(sieve[value * value::value]))
    return [value for value in range(limit + 1) if sieve[value]]


def balanced_prod(values):
    level = list(values)
    while len(level) > 1:
        level = [level[i] * level[i + 1] if i + 1 < len(level)
                 else level[i] for i in range(0, len(level), 2)]
    return level[0] if level else 1


def batch_small_gcds(numbers):
    # gcd(number, primorial of primes below 30000) for each
    # number, via a remainder tree over the numbers' product
    # tree.  A result above 1 is the product of the distinct
    # prime factors below 30000; splitting the number into that
    # gcd and the quotient keeps every factor, with multiplicity
    # recovered when both parts are factored.
    primorial = balanced_prod(primes_upto(30000))
    level = list(numbers)
    tree = [level]
    while len(level) > 1:
        level = [level[i] * level[i + 1] if i + 1 < len(level)
                 else level[i] for i in range(0, len(level), 2)]
        tree.append(level)
    remainders = [primorial % tree[-1][0]]
    for depth in range(len(tree) - 1, 0, -1):
        children = tree[depth - 1]
        narrowed = []
        for index, remainder in enumerate(remainders):
            narrowed.append(remainder % children[2 * index])
            if 2 * index + 1 < len(children):
                narrowed.append(remainder % children[2 * index + 1])
        remainders = narrowed
    return [gcd(number, remainder)
            for number, remainder in zip(numbers, remainders)]


def pm1_exponent(bound=2000):
    # lcm(1..bound), as the product of the largest prime powers
    # not exceeding the bound.
    exponent = 1
    for prime in primes_upto(bound):
        power = prime
        while power * prime <= bound:
            power *= prime
        exponent *= power
    return exponent


def brent_factor(number, step=1):
    y = 2
    radius = 1
    divisor = 1
    while divisor == 1:
        x = y
        left = radius
        while left >= 4:
            y = (y * y + step) % number
            y = (y * y + step) % number
            y = (y * y + step) % number
            y = (y * y + step) % number
            left -= 4
        for _ in range(left):
            y = (y * y + step) % number
        done = 0
        while done < radius and divisor == 1:
            saved = y
            product = 1
            for _ in range(min(128, radius - done)):
                y = (y * y + step) % number
                product = product * (x - y) % number
            divisor = gcd(product, number)
            done += 128
        radius *= 2
    if divisor < number:
        return divisor
    while True:
        saved = (saved * saved + step) % number
        divisor = gcd(x - saved, number)
        if divisor > 1:
            break
    if divisor < number:
        return divisor
    return brent_factor(number, step + 1)


def packed_factors(numbers):
    # One Brent run modulo the product of the group.  Returns a
    # dict mapping each member to a nontrivial factor of it.
    remaining = list(numbers)
    found = {}
    replay_failures = {}
    modulus = prod(remaining)
    y = 2
    radius = 1
    while remaining:
        if len(remaining) == 1:
            found[remaining[0]] = brent_factor(remaining[0])
            break
        x = y
        # The advance half of each phase is a bare iteration with
        # no gcd bookkeeping; unrolling it four ways measured
        # about 1% faster overall than the plain loop.
        left = radius
        while left >= 4:
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            y = (y * y + 1) % modulus
            left -= 4
        for _ in range(left):
            y = (y * y + 1) % modulus
        done = 0
        while done < radius and len(remaining) > 1:
            saved = y
            product = 1
            take = min(128, radius - done)
            for _ in range(take):
                y = (y * y + 1) % modulus
                product = product * (x - y) % modulus
            common = gcd(product, modulus)
            done += 128
            if common == 1:
                continue
            still = []
            for number in remaining:
                divisor = gcd(common, number)
                if divisor == 1:
                    still.append(number)
                elif divisor < number:
                    found[number] = divisor
                else:
                    # Both factors surfaced in the same batch;
                    # replay the batch against this member alone.
                    replay = saved % number
                    anchor = x % number
                    divisor = 1
                    for _ in range(take):
                        replay = (replay * replay + 1) % number
                        divisor = gcd(anchor - replay, number)
                        if 1 < divisor < number:
                            break
                    if 1 < divisor < number:
                        found[number] = divisor
                    else:
                        # A prime power can return to the anchor
                        # modulo the whole power whenever it
                        # returns modulo the prime, so no batch
                        # ever isolates the prime.  After a second
                        # failed replay, factor this member alone
                        # with a different polynomial.
                        replay_failures[number] = (
                            replay_failures.get(number, 0) + 1)
                        if replay_failures[number] >= 2:
                            found[number] = brent_factor(number, 2)
                        else:
                            still.append(number)
            if len(still) < len(remaining):
                remaining = still
                if len(remaining) > 1:
                    modulus = prod(remaining)
                    y %= modulus
                    x %= modulus
        radius *= 2
        if radius > 1 << 20:
            for number in remaining:
                found[number] = brent_factor(number, 2)
            break
    return found


def perfect_power(number):
    # Odd prime powers that the square check misses.  A float
    # root lands within a step or two at this size; the exact
    # integer power decides.
    for exponent in (3, 5):
        root = round(number ** (1.0 / exponent))
        while (root + 1) ** exponent <= number:
            root += 1
        while root ** exponent > number:
            root -= 1
        if root > 1 and root ** exponent == number:
            return root, exponent
    return None


def factor_all(values):
    answers = {}
    # Work items are (original value, remainder still to split);
    # factors found so far accumulate per original value.
    pending = []
    for value in values:
        if value in answers:
            continue
        answers[value] = []
        remainder = strip_small(value, answers[value])
        if remainder > 1:
            pending.append((value, remainder))
    batch_done = False
    pm1_tried = set()
    pm1_rounds = 0
    exponent = None
    while pending:
        composites = []
        deferred = []
        for value, remainder in pending:
            root = isqrt(remainder)
            if root * root == remainder:
                deferred.append((value, root))
                deferred.append((value, root))
            elif is_prime(remainder):
                answers[value].append(remainder)
            elif (power := perfect_power(remainder)) is not None:
                root, exponent_power = power
                deferred.extend([(value, root)] * exponent_power)
            else:
                composites.append((value, remainder))
        pending = deferred
        if not composites:
            continue
        # Pre-stages only pay on large remainders: below 2**36
        # rho collides within about 2**18 steps at worst and
        # usually far sooner, so small composites go straight
        # there.  The batch stage also needs enough members for
        # the shared remainder tree to beat per-number work.
        big = [(value, remainder) for value, remainder in composites
               if remainder.bit_length() > 36]
        if not batch_done and len(big) >= 16:
            batch_done = True
            distinct = sorted({remainder for _, remainder in big})
            common = dict(zip(distinct, batch_small_gcds(distinct)))
            rest = [(value, remainder)
                    for value, remainder in composites
                    if remainder.bit_length() <= 36]
            for value, remainder in big:
                divisor = common[remainder]
                if 1 < divisor < remainder:
                    pending.append((value, divisor))
                    pending.append((value, remainder // divisor))
                else:
                    rest.append((value, remainder))
            if pending:
                pending.extend(rest)
                continue
            composites = rest
            if not composites:
                continue
        if pm1_rounds < 2:
            targets = sorted(
                {remainder for _, remainder in composites
                 if remainder.bit_length() > 36
                 and remainder not in pm1_tried}, reverse=True)
            if targets:
                pm1_rounds += 1
                pm1_tried.update(targets)
                if exponent is None:
                    exponent = pm1_exponent()
                split = {}
                full_hits = []
                for start in range(0, len(targets), 8):
                    group = targets[start:start + 8]
                    raised = pow(2, exponent, prod(group))
                    for number in group:
                        divisor = gcd(raised - 1, number)
                        if 1 < divisor < number:
                            split[number] = divisor
                        elif divisor == number:
                            # Every prime factor is smooth for
                            # base 2; a different base usually
                            # separates them.
                            full_hits.append(number)
                if full_hits:
                    raised = pow(3, exponent, prod(full_hits))
                    for number in full_hits:
                        divisor = gcd(raised - 1, number)
                        if 1 < divisor < number:
                            split[number] = divisor
                if split:
                    rest = []
                    for value, remainder in composites:
                        if remainder in split:
                            divisor = split[remainder]
                            pending.append((value, divisor))
                            pending.append(
                                (value, remainder // divisor))
                        else:
                            rest.append((value, remainder))
                    pending.extend(rest)
                    continue
        # Group distinct composite remainders, hardest first.
        distinct = sorted({remainder for _, remainder in composites},
                          reverse=True)
        split = {}
        for start in range(0, len(distinct), 8):
            group = distinct[start:start + 8]
            if len(group) == 1:
                split[group[0]] = brent_factor(group[0])
            else:
                split.update(packed_factors(group))
        for value, remainder in composites:
            divisor = split[remainder]
            pending.append((value, divisor))
            pending.append((value, remainder // divisor))
    result = {}
    for value, factors in answers.items():
        factors.sort()
        result[value] = " ".join(map(str, factors))
    return result


input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
name = os.listdir(input_dir)[0]
with open(os.path.join(input_dir, name)) as source:
    values = [int(token) for token in source.read().split()]
wanted = values[1:values[0] + 1]
answers = factor_all(wanted)
lines = [answers[value] for value in wanted]
with open(os.path.join(output_dir, name[:-3] + ".out"), "w") as target:
    target.write("\n".join(lines))
