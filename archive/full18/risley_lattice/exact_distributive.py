"""Bounded exact expansion of small sum squares before radical elimination.

This is an arithmetic representation choice, not approximate simplification.
For m <= max_square_terms summands, sq uses m diagonal and m(m-1)/2
cross terms. Larger sums and other nodes keep the original factored square.
Addition also distributes scalar multiples over sums so subtraction can expose
the resulting cancellations; it does not expand products of nonconstant sums.
The base node/time limits and positive-root domain contract remain unchanged.
"""
from collections import Counter
from fractions import Fraction as F

if __package__:
    from .exact_optical_predicate import Circuit
else:
    from exact_optical_predicate import Circuit


class DistributiveCircuit(Circuit):
    def __init__(self, max_nodes=500000, seconds=45, max_square_terms=4):
        if type(max_square_terms) is not int or max_square_terms < 0:
            raise ValueError('max_square_terms must be a nonnegative integer')
        self.max_square_terms = max_square_terms
        self.distributive_stats = Counter()
        self.square_cache = {}
        super().__init__(max_nodes=max_nodes, seconds=seconds)

    def add(self, *values):
        constant = F(0)
        terms = {}
        pending = [(node, F(1)) for node in values]
        while pending:
            node, scale = pending.pop()
            if scale == 0:
                continue
            data = self.nodes[node]
            if data[0] == 'const':
                constant += scale*data[1]
            elif data[0] == 'sum':
                constant += scale*data[1]
                pending.extend((child, scale*coefficient) for child, coefficient in data[2])
            elif data[0] == 'product':
                base = self.product(F(1), data[2])
                coefficient = scale*data[1]
                if self.nodes[base][0] == 'sum':
                    pending.append((base, coefficient))
                    self.distributive_stats['scalar_sum_distributions'] += 1
                else:
                    terms[base] = terms.get(base, F(0))+coefficient
            else:
                terms[node] = terms.get(node, F(0))+scale
        terms = tuple(sorted((child, coefficient) for child, coefficient in terms.items() if coefficient))
        if not terms:
            return self.const(constant)
        if constant == 0 and len(terms) == 1:
            child, coefficient = terms[0]
            return self.product(coefficient, [(child, 1)])
        mask = 0
        for child, _ in terms:
            mask |= self.masks[child]
        return self.put(('sum', constant, terms), mask)

    def sq(self, node):
        if node in self.square_cache:
            return self.square_cache[node]
        data = self.nodes[node]
        if data[0] == 'sum':
            summands = list(data[2])
            if data[1]:
                summands.append((self.one, data[1]))
            if len(summands) <= self.max_square_terms:
                terms = []
                for position, (child, coefficient) in enumerate(summands):
                    terms.append(self.product(coefficient*coefficient, [(child, 2)]))
                    for other, scale in summands[position+1:]:
                        terms.append(self.product(2*coefficient*scale, [(child, 1), (other, 1)]))
                answer = self.add(*terms)
                self.distributive_stats['expanded_squares'] += 1
                self.distributive_stats['generated_diagonal_and_cross_terms'] += len(terms)
            else:
                answer = super().sq(node)
                self.distributive_stats['large_squares_kept_factored'] += 1
        else:
            answer = super().sq(node)
        self.square_cache[node] = answer
        return answer
