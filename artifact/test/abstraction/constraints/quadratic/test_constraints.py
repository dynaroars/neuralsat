import unittest
import torch
from artifact.support.quadratic import problem, dense_form, direct_terms
from neuralsat.settings import DEFAULTS
from neuralsat.common.budget import Budget


class QuadraticConstraintTests(unittest.TestCase):
    # Check both quadratic relation families against direct equations and an independent dense solve.
    def setUp(self):
        # Initialize two distinct batched multiplier assignments on a biased residual graph.
        torch.manual_seed(DEFAULTS.test_seed)
        self.problem = problem()
        with torch.no_grad():
            for value in self.problem.state.equality:
                value.copy_(torch.rand_like(value)*0.4-0.2)
            for value in [*self.problem.state.difference, *self.problem.state.linear, self.problem.state.inputs]:
                value.copy_(torch.rand_like(value)*0.1)
            self.problem.state.slack.zero_()

    def test_quadratic_assembly_matches_both_original_relations(self):
        # Compare the assembled polynomial with direct equality and inequality products at arbitrary hidden values.
        diagonal, cross, linear, constant = self.problem.build()
        matrix, vector = dense_form(diagonal, cross, linear)
        coordinates = [torch.rand_like(value)*1.8-0.9 for value in linear]
        t = torch.cat(coordinates, -1)
        actual = constant+(vector*t).sum(-1)-torch.einsum('qi,qij,qj->q', t, matrix, t)
        expected = direct_terms(self.problem, coordinates)
        torch.testing.assert_close(actual, expected, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)

    def test_block_support_matches_dense_solve_and_both_families_have_gradients(self):
        # Replay the block bound using its full Hessian and verify that both multiplier families participate.
        upper, gammas = self.problem.certificate()
        diagonal, cross, linear, constant = self.problem.build()
        matrix, vector = dense_form(diagonal, cross, linear)
        gamma = torch.cat(gammas, -1)
        hessian = matrix+torch.diag_embed(gamma)
        solution = torch.linalg.solve(hessian, vector[..., None]).squeeze(-1)
        expected = constant+gamma.sum(-1)+(vector*solution).sum(-1)/4
        torch.testing.assert_close(upper, expected, atol=DEFAULTS.test_tolerance, rtol=DEFAULTS.test_tolerance)
        upper.sum().backward()
        for values in (self.problem.state.equality, self.problem.state.difference):
            self.assertTrue(all(value.grad is not None and torch.isfinite(value.grad).all() for value in values))
            self.assertGreater(sum(float(value.grad.abs().sum()) for value in values), 0)

    def test_optimization_retains_replayable_parameters(self):
        # Retain the best parameters independently for each batched objective after joint optimization.
        initial = self.problem.certificate()[0].detach()
        upper = self.problem.optimize(Budget(None))
        torch.testing.assert_close(upper, self.problem.certificate()[0].detach())
        self.assertTrue((upper <= initial+DEFAULTS.test_tolerance).all())
        self.assertTrue(all((value >= 0).all() for value in self.problem.state.difference))

    def test_bound_covers_feasible_nonlinear_executions(self):
        # Check actual paired residual-network executions against the constrained quadratic upper bound.
        problem = self.problem
        geometry = problem.geometry
        x = torch.rand(4096, 2, device=problem.reference.device, dtype=problem.reference.dtype)*2-1
        y = (x+(torch.rand_like(x)*2-1)*geometry.distance[0]).clamp(-1, 1)
        left, right = [x], [y]
        for weight, bias in zip(geometry.graph.weights, geometry.graph.biases, strict=True):
            left.append((torch.cat(left, -1) @ weight.T+bias).relu())
            right.append((torch.cat(right, -1) @ weight.T+bias).relu())
        source = torch.einsum('sn,qkn->qsk', torch.cat(left, -1), problem.objective.source)
        source = (source+problem.objective.source_bias[:, None]).amin(-1)
        destination = torch.einsum('sn,qkn->qsk', torch.cat(right, -1), problem.objective.destination)
        feasible = ((destination+problem.objective.destination_bias[:, None]) >= 0).all(-1) & (source >= 0)
        self.assertTrue(feasible.any())
        upper = problem.optimize(Budget(None))
        self.assertTrue(((source-upper[:, None] <= DEFAULTS.test_tolerance) | ~feasible).all())

    def test_float32_graph_uses_quadratic_working_precision(self):
        # Convert model coefficients and objectives together before constructing Schur factors.
        from neuralsat.compiler.relaxation.quadratic import QuadraticCertificate
        problem = self.problem
        graph = problem.geometry.graph.to(torch.float32)
        certificate = QuadraticCertificate(graph, problem.objective.to(torch.float32),
                                           problem.geometry.distance[0].float(), problem.lower, problem.upper)
        result = certificate.optimize(Budget(0), DEFAULTS, None)
        self.assertEqual(result.upper.dtype, getattr(torch, DEFAULTS.sector_dtype))
        self.assertTrue(torch.isfinite(result.upper).all())
