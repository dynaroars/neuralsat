import unittest
from dataclasses import replace
import torch
from neuralsat.settings import DEFAULTS
from neuralsat.abstraction.bounding.optimization.optimizer import optimize
from neuralsat.abstraction.bounding.intervals.bounds import Bounds
from neuralsat.abstraction.bounding.intervals.propagation import propagate
from neuralsat.abstraction.representation.graph.sequential import from_sequential
from neuralsat.abstraction.representation.graph.structure import Graph, Node
from neuralsat.abstraction.operators.activation.relu import ReLU
from neuralsat.abstraction.representation.state.cache import BoundCache
from neuralsat.abstraction.bounding.mining.pool import ConflictPool
from neuralsat.abstraction.bounding.mining.planes import consequences
from neuralsat.abstraction.bounding.mining.context import CertifiedScore
from neuralsat.abstraction.bounding.mining.context import Context
from neuralsat.abstraction.bounding.mining.cover import certify
from neuralsat.abstraction.bounding.mining.resolution import strengthen
from neuralsat.abstraction.constraints.affine.score import identity
from neuralsat.abstraction.constraints.hidden.sparse import HiddenCuts, allocate
from neuralsat.abstraction.constraints.hidden.region import RegionCuts
from neuralsat.abstraction.constraints.affine.score import PredicateScore
from neuralsat.abstraction.representation.state.relaxation import BoundState
from neuralsat.search.domains.batch import DomainBatch
from neuralsat.search.domains.storage import DomainStorage


def fixture():
    # Construct the reference indicator network on two differently sized input regions.
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.ReLU(), torch.nn.Linear(3, 2)).to(device='cuda', dtype=torch.float64)
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[1., 1.], [1., -1.], [1., 0.]], device='cuda'))
        model[0].bias.zero_()
        model[2].weight.copy_(torch.tensor([[0., 0., 1.], [2., 2., 0.]], device='cuda'))
        model[2].bias.zero_()
    graph = from_sequential(model)
    radius = torch.tensor([[0.5, 0.5], [0.25, 0.25]], device='cuda', dtype=torch.float64)
    inputs = {'input': Bounds(-radius, radius)}
    objectives = {'2': torch.tensor([[[1., -1.], [-1., 1.]]], device='cuda', dtype=torch.float64).expand(2, -1, -1)}
    return model, graph, inputs, objectives


class MiningTests(unittest.TestCase):
    # Exercise certificate-aware mining through optimization, queues, and search-time conflict sharing.
    def setUp(self):
        # Require GPU execution and use small deterministic mining budgets for focused tests.
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required.')
        self.settings = replace(DEFAULTS, slope_iterations=40, branch_iterations=20, slope_dtype='float64',
                                optimize_intermediate=False, hidden_mining='certified', mining_singles=3,
                                mining_pairs=3, mining_refine_cases=0, mining_case_iterations=40,
                                mining_keep_iterations=40, mining_max_cuts=3, mining_value_candidates=0,
                                mining_nonlinear_candidates=0)

    def test_batched_mining_improves_and_stays_below_exact_grid(self):
        # Improve the reference bound while preserving each domain and objective's valid lower bound.
        model, graph, inputs, objectives = fixture()
        values = propagate(graph, inputs)
        plain = optimize(graph, values, objectives, settings=replace(self.settings, hidden_mining='disabled'))
        mined = optimize(graph, values, objectives, settings=self.settings)
        self.assertTrue(bool((mined.lower >= plain.lower).all()))
        self.assertGreater(float((mined.lower-plain.lower)[:, 0].min()), 0.05)
        grid = torch.cartesian_prod(torch.linspace(-1, 1, 101, device='cuda', dtype=torch.float64),
                                    torch.linspace(-1, 1, 101, device='cuda', dtype=torch.float64))
        for index in range(2):
            output = model(grid*inputs['input'].upper[index])
            exact = (output@objectives['2'][index].T).amin(0)
            self.assertTrue(bool((mined.lower[index] <= exact+1e-8).all()))
        self.assertTrue(any(bool(value.any()) for key, value in mined.state.mining.items() if key.endswith('/active')))
        self.assertTrue(bool((mined.state.mining['rounds'] == 1).all()))

    def test_selected_queue_preserves_cut_certificates_and_warm_beta(self):
        # Duplicate and reorder mined domains without changing their cut identities or certificates.
        _, graph, inputs, objectives = fixture()
        mined = optimize(graph, propagate(graph, inputs), objectives, settings=self.settings)
        cache = BoundCache()
        cache.retain(('verification',), mined)
        batch = DomainBatch.root(inputs, mined.lower[:, 0], cache, self.settings)
        storage = DomainStorage(batch, self.settings)
        chosen = torch.tensor([1, 0, 1])
        selected = storage.select(chosen)
        state = selected.cache.state(('verification',))
        for key, value in mined.state.mining.items():
            torch.testing.assert_close(state.mining[key], value[chosen.to('cuda')])
        for key, value in mined.state.beta.items():
            torch.testing.assert_close(state.beta[key], value[chosen.to('cuda')])
        result = optimize(graph, propagate(graph, selected.inputs),
                          {name: value[chosen.to('cuda')] for name, value in objectives.items()},
                          warm_state=state, settings=self.settings)
        self.assertTrue(bool(torch.isfinite(result.lower).all()))

    def test_scalar_activation_and_nonlinear_candidates_execute(self):
        # Mine a scalar activation and its square without assuming a feature axis exists.
        graph = Graph(('x',), (Node('relu', ReLU(), ('x',)), Node('second', ReLU(), ('relu',))))
        inputs = {'x': Bounds(torch.tensor([-1., -2.], device='cuda', dtype=torch.float64), torch.ones(2, device='cuda', dtype=torch.float64))}
        settings = replace(self.settings, slope_iterations=2, mining_singles=1, mining_pairs=0,
                           mining_case_iterations=2, mining_keep_iterations=2, mining_value_candidates=1,
                           mining_nonlinear_candidates=1, mining_cover_depth=1)
        result = optimize(graph, propagate(graph, inputs), {'second': -torch.ones(2, 1, device='cuda', dtype=torch.float64)}, settings=settings)
        self.assertTrue(bool(torch.isfinite(result.lower).all()))
        self.assertTrue(bool((result.lower <= -1+1e-8).all()))

    def test_predicate_certificates_are_applied_after_normalization(self):
        # Cap the normalized predicate margin instead of comparing certificates to raw affine bounds.
        prototype = torch.zeros(1, 2, device='cuda')
        data = allocate(prototype, 1, 3)
        data['active'].fill_(True)
        data['certificate'].fill_(0.7)
        cut = HiddenCuts('cut', 'indicator', (), (), data)
        state = BoundState(beta={'cut': torch.ones(1, 2, 1, device='cuda'),
                                 'predicate': torch.tensor([[[0., 3.], [1., 0.]]], device='cuda')})
        score = PredicateScore(torch.ones_like(prototype), torch.ones_like(prototype, dtype=torch.bool), 'predicate')
        actual = CertifiedScore(score, (cut,))(torch.tensor([[3., 0.]], device='cuda'), state)
        torch.testing.assert_close(actual, torch.tensor([[0.7, 0.5]], device='cuda'))

    def test_region_fold_rejects_objective_relative_facts(self):
        # Allow unconditional value facts in intermediate bounds while masking finite conflict certificates.
        data = allocate(torch.zeros(1, 2, device='cuda'), 1, 3)
        data['node'][..., 0] = 0
        data['coefficient'][..., 0] = 1
        data['rhs'].fill_(2)
        data['active'].fill_(True)
        data['certificate'][:, 1] = 0.5
        cut = RegionCuts('region', ('hidden',), ((1,),), data)
        terms, bias = cut.terms(torch.ones(1, 3, 2, device='cuda'))
        torch.testing.assert_close(terms['hidden'], torch.ones(1, 3, 1, device='cuda'))
        torch.testing.assert_close(bias, torch.full((1, 3), -2., device='cuda'))

    def test_polynomial_consequences_hold_for_exact_product(self):
        # Validate affine consequences of a product-plus-square range against concrete evaluations.
        boxes = ((torch.tensor([-1.], device='cuda'), torch.tensor([2.], device='cuda')),
                 (torch.tensor([0.], device='cuda'), torch.tensor([1.], device='cuda')),
                 (torch.tensor([-2.], device='cuda'), torch.tensor([3.], device='cuda')))
        points = torch.rand(1000, 3, device='cuda')*torch.tensor([3., 1., 5.], device='cuda')+torch.tensor([-1., 0., -2.], device='cuda')
        for coefficient, rhs in consequences(boxes, ((0, 1), (2, 2)), torch.tensor([[-1.]], device='cuda'), torch.tensor([[11.]], device='cuda')):
            self.assertTrue(bool(((points*coefficient).sum(-1) <= rhs.item()+1e-5).all()))

    def test_search_pool_shares_only_complete_root_scoped_phase_histories(self):
        # Learn a closed branch and share its clause with siblings but never with another root case.
        _, graph, inputs, _ = fixture()
        pool = ConflictPool(graph, inputs, self.settings)
        cache = BoundCache({('split', 'node'): torch.zeros(2, 1, device='cuda', dtype=torch.long),
                            ('split', 'coordinate'): torch.ones(2, 1, device='cuda', dtype=torch.long),
                            ('split', 'point'): torch.zeros(2, 1, device='cuda'),
                            ('split', 'sign'): -torch.ones(2, 1, device='cuda'),
                            ('certified', ('verification',)): torch.tensor([[0.4, 0.6], [0.1, 0.2]], device='cuda')})
        batch = DomainBatch.root(inputs, torch.zeros(2, device='cuda'), cache, self.settings)
        pool.observe(batch, torch.tensor([True, False], device='cuda'))
        selected = batch.select(torch.tensor([1, 0, 0], device='cuda'))
        inherited = selected.cache
        pool.apply(selected, inherited)
        active = inherited.tensors['mining', ('verification',), 'indicator@search/active']
        self.assertFalse(bool(active[0].any()))
        self.assertTrue(bool(active[1:, :, 0].all()))
        coefficient = inherited.tensors['mining', ('verification',), 'indicator@search/coefficient']
        self.assertTrue(bool((coefficient[1:, :, 0, 0] == 1).all()))

    def test_relative_floor_keeps_discharged_region_certificate(self):
        # Certify a stronger hidden floor only on the uncovered half while retaining the other half's objective bound.
        graph = Graph(('x',), ())
        inputs = {'x': Bounds(torch.tensor([[-1.]], device='cuda', dtype=torch.float64), torch.tensor([[1.]], device='cuda', dtype=torch.float64))}
        objective = torch.ones(1, 1, 1, device='cuda', dtype=torch.float64)
        context = Context(graph, inputs, {'x': objective}, (), replace(self.settings, mining_cover_depth=1), None, None, identity)
        root, absolute, relative, excluded = certify(context, {'x': -objective}, torch.tensor([[-1.]], device='cuda'))
        torch.testing.assert_close(root, torch.tensor([[-1.]], device='cuda', dtype=torch.float64))
        torch.testing.assert_close(absolute, root)
        torch.testing.assert_close(relative, torch.zeros_like(root))
        torch.testing.assert_close(excluded, torch.zeros_like(root))

    def test_complementary_branch_resolution_preserves_cover_certificate(self):
        # Remove a historical phase only after both complementary branches have certificates.
        first = ((1, 0, 1), (3, 2, 1))
        second = ((1, 0, 1), (3, 2, -1))
        entries = [(first, torch.tensor([0.5, 0.9]))]
        resolved = strengthen(second, torch.tensor([0.8, 0.7]), entries)
        self.assertEqual(resolved[0][0], ((1, 0, 1),))
        torch.testing.assert_close(resolved[0][1], torch.tensor([0.5, 0.7]))
