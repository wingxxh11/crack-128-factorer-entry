import os
from math import gcd, isqrt, prod

# Batch factorer for up to 128 integers below 2**62.
#
# Small factors are stripped with gcds against primorial chunks
# (the product of each block of 32 primes below 1000), which the
# C implementation of gcd handles far faster than a Python trial
# division loop.  Primality is decided by deterministic
# Miller-Rabin base sets chosen by size.  Composite remainders
# are factored eight at a time by running Brent's Pollard rho on
# the product of the group: one big-integer iteration advances
# the rho sequence modulo every member at once (its projections
# are the individual sequences), and a batched gcd reveals a
# factor of whichever member collides first.  The Brent phase
# schedule is kept across extractions, so the total number of
# iterations tracks the hardest member of the group rather than
# the sum over members.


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
                root, exponent = power
                deferred.extend([(value, root)] * exponent)
            else:
                composites.append((value, remainder))
        pending = deferred
        if not composites:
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


name = os.listdir("/input")[0]
with open("/input/" + name) as source:
    values = [int(token) for token in source.read().split()]
wanted = values[1:values[0] + 1]
answers = factor_all(wanted)
lines = [answers[value] for value in wanted]
with open("/output/" + name[:-3] + ".out", "w") as target:
    target.write("\n".join(lines))
