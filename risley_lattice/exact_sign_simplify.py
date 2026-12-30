"""Exact structural sign simplifications, with the original compiler format.

All reductions are valid on the same strictly positive radicand domain as
``SignCompiler``. They add no prior or nonvanishing assumptions. In particular,
factoring ``G*(A+B*sqrt(R))`` retains sign(G), including its zero case; it is
never division by G. The caller MUST still conjoin every declared root guard,
even when a radical disappears from the simplified output.

This module does not change the frozen base compiler. When loading modules by
file path to avoid package initialization, load ``exact_optical_predicate``
under that name first, then this module.
"""
from collections import Counter
from fractions import Fraction as F

if __package__:
    from .exact_optical_predicate import SignCompiler
else:
    from exact_optical_predicate import SignCompiler


ALL_SIGNS = frozenset((-1, 0, 1))


class SimplifyingSignCompiler(SignCompiler):
    """Drop-in compiler with conservative sign inference and exact factoring.

The serialized arithmetic/sign node grammars are unchanged. ``possible_signs``
is a structural enclosure, not a test at parameter values. It recognizes
positive constants plus nonnegative terms, including squares of arbitrary
radical expressions, but makes no claim to recognize every positive polynomial.
"""

    def __init__(self, circuit):
        super().__init__(circuit)
        self.possible_cache = {}
        self.simplification_stats = Counter()

    def possible_signs(self, node):
        """An exact superset of signs on the declared positive-root domain."""
        if node in self.possible_cache:
            return self.possible_cache[node]
        data = self.c.nodes[node]
        if data[0] == 'const':
            value = data[1]
            result = frozenset(((value > 0) - (value < 0),))
        elif data[0] == 'var':
            result = ALL_SIGNS
        elif data[0] == 'root':
            result = frozenset((1,))
        elif data[0] == 'product':
            result = frozenset(((data[1] > 0) - (data[1] < 0),))
            for child, power in data[2]:
                incoming = self.possible_signs(child)
                if power % 2 == 0:
                    incoming = frozenset(int(s != 0) for s in incoming)
                result = frozenset(a*b for a in result for b in incoming)
        elif data[0] == 'sum':
            terms = [frozenset(((data[1] > 0) - (data[1] < 0),))]
            for child, coefficient in data[2]:
                scale = (coefficient > 0) - (coefficient < 0)
                terms.append(frozenset(scale*s for s in self.possible_signs(child)))
            if all(term <= frozenset((0, 1)) for term in terms):
                result = (frozenset((1,)) if any(term == frozenset((1,)) for term in terms)
                          else frozenset((0, 1)))
            elif all(term <= frozenset((-1, 0)) for term in terms):
                result = (frozenset((-1,)) if any(term == frozenset((-1,)) for term in terms)
                          else frozenset((-1, 0)))
            else:
                result = ALL_SIGNS
            if all(term == frozenset((0,)) for term in terms):
                result = frozenset((0,))
        else:
            raise AssertionError('Unsupported arithmetic operation: '+str(data[0]))
        self.possible_cache[node] = result
        return result

    def _factors(self, node):
        data = self.c.nodes[node]
        if data[0] == 'const':
            return data[1], {}
        if data[0] == 'product':
            return data[1], dict(data[2])
        return F(1), {node: 1}

    @staticmethod
    def _intersection(factors):
        if not factors:
            return {}
        common = dict(factors[0])
        for other in factors[1:]:
            common = {child: min(power, other[child])
                      for child, power in common.items() if child in other}
        return common

    def _strip(self, coefficient, powers, common):
        # This is syntactic product reconstruction, never field division.
        return self.c.product(coefficient, [(child, power-common.get(child, 0))
                                           for child, power in powers.items()])

    def _factor_sum(self, node):
        data = self.c.nodes[node]
        if data[0] != 'sum' or data[1] != 0 or len(data[2]) < 2:
            return None
        pieces = []
        for child, scale in data[2]:
            coefficient, powers = self._factors(child)
            pieces.append((scale*coefficient, powers))
        common = self._intersection([powers for _, powers in pieces])
        if not common:
            return None
        factor = self.c.product(F(1), common.items())
        remainder = self.c.add(*(self._strip(coefficient, powers, common)
                                 for coefficient, powers in pieces))
        return factor, remainder

    def _nonzero(self, sign_node):
        value = self.value(sign_node)
        if value is not None:
            return self.constants[int(value != 0)]
        data = self.nodes[sign_node]
        if data[0] == 'nonzero':
            return sign_node
        return self.put(('nonzero', sign_node))

    def _quadratic_sign(self, A, B, radicand):
        # A and B contain only roots lower than sqrt(radicand). A common
        # factor is retained in the sign result before forming any norm.
        factor_sign = self.constants[1]
        if A != self.c.zero and B != self.c.zero:
            ac, ap = self._factors(A)
            bc, bp = self._factors(B)
            common = self._intersection((ap, bp))
            if common:
                factor_sign = self.sign(self.c.product(F(1), common.items()))
                A, B = self._strip(ac, ap, common), self._strip(bc, bp, common)
                self.simplification_stats['quadratic_common_factors'] += 1
        sa, sb = self.sign(A), self.sign(B)
        va, vb = self.value(sa), self.value(sb)
        if va == 0:
            answer = sb
        elif vb == 0 or (va is not None and va == vb):
            answer = sa
        else:
            norm = self.c.sub(self.c.sq(A), self.c.mul(self.c.sq(B), radicand))
            sc = self.sign(norm)
            if va is not None and vb is not None:
                answer = self.times((sa, sc))
            else:
                answer = self.put(('quadratic_sign', sa, sb, sc))
        return self.times((factor_sign, answer))

    def sign(self, node):
        if node in self.cache:
            return self.cache[node]
        c = self.c
        data = c.nodes[node]
        possible = self.possible_signs(node)
        if len(possible) == 1:
            answer = self.constants[next(iter(possible))]
            if data[0] not in ('const', 'root'):
                self.simplification_stats['inferred_constant_signs'] += 1
        elif data[0] == 'product':
            # Crucially this also handles root-free products, before making
            # a polynomial atom. An even factor is nonnegative, not positive.
            factors = [self.constants[(data[1] > 0) - (data[1] < 0)]]
            for child, power in data[2]:
                child_sign = self.sign(child)
                factors.append(child_sign if power % 2 else self._nonzero(child_sign))
            answer = self.times(factors)
            if c.masks[node] == 0:
                self.simplification_stats['root_free_products'] += 1
        else:
            factored = self._factor_sum(node)
            if factored is not None:
                factor, remainder = factored
                answer = self.times((self.sign(factor), self.sign(remainder)))
                self.simplification_stats['sum_common_factors'] += 1
            elif c.masks[node] == 0:
                answer = self.put(('polynomial', node))
            else:
                j = c.masks[node].bit_length()-1
                A, B = self.split(node, j)
                answer = self._quadratic_sign(A, B, c.roots[j][2])
        self.cache[node] = answer
        return answer

    def export(self, guards):
        result = super().export(guards)
        result['compiler'] = 'SimplifyingSignCompiler-v1'
        result['stats']['structural_simplifications'] = dict(self.simplification_stats)
        result['simplification_contract'] = {
            'domain': 'Every declared radicand is strictly positive; retain all root guards.',
            'factor_rule': 'sign(G*H)=sign(G)*sign(H), including G=0.',
            'positive_sum_rule': 'Nonnegative terms and at least one strictly positive term.',
            'additional_parameter_assumptions': False,
            'field_divisions': 0,
            'complete_positive_polynomial_recognition': False,
        }
        return result
