from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import csv
import torch
from neuralsat.abstraction.bounding.optimization import engine as optimization_engine
from artifact.support.observed_method import ObservedMethod
from artifact.support.fsb_trajectory import expand_alpha


class ReferenceSteps:
    # Capture the first reference child optimizer's parameters and gradients in native coordinate order.
    def __init__(self, abstractor, replay, batch):
        # Retain the explicit sequential node mapping and child split-slot layout.
        self.abstractor, self.replay, self.batch = abstractor, replay, batch
        self.steps, self.lower = [], None
        self.stack = ExitStack()

    def __enter__(self):
        # Observe actual Adam updates and final-node CROWN evaluations without replacing their computations.
        net = self.abstractor.net
        self.stack.enter_context(patch.object(torch.optim.Adam, 'step', ObservedMethod(torch.optim.Adam.step, self.step)))
        self.stack.enter_context(patch.object(type(net), 'backward_general', ObservedMethod(type(net).backward_general, self.bound)))
        return self

    def __exit__(self, *args):
        # Restore optimizer and bound methods before native replay begins.
        return self.stack.__exit__(*args)

    def bound(self, original, net, *args, **kwargs):
        # Preserve the raw lower bound produced immediately before each optimization update.
        result = original(net, *args, **kwargs)
        node = kwargs.get('bound_node', args[0] if args else None)
        if node.name == net.final_name:
            self.lower = result[0].detach().cpu().clone()
        return result

    def step(self, original, optimizer, *args, **kwargs):
        # Snapshot lower-direction alpha and node-local beta values and gradients before the reference Adam update.
        alpha, alpha_grad = {}, {}
        net = self.abstractor.net
        for source, name, activation in zip(net.split_nodes, self.replay.names, self.replay.activations, strict=True):
            relu = net.split_activations[source.name][0][0]
            value = relu.alpha[net.final_name]
            gradient = torch.zeros_like(value) if value.grad is None else value.grad
            features = self.batch.cache.tensors['lower', name].shape[2:]
            alpha[activation.name] = expand_alpha(relu, value, features).detach().cpu().clone()
            alpha_grad[activation.name] = expand_alpha(relu, gradient, features).detach().cpu().clone()
        signs = self.batch.cache.tensors['split', 'sign']
        nodes = self.batch.cache.tensors['split', 'node']
        width = int((signs != 0).any(0).nonzero().max())+1
        beta = signs.new_zeros(len(self.batch), 1, width)
        beta_grad = torch.zeros_like(beta)
        for index, source in enumerate(net.split_nodes):
            values = source.sparse_betas
            if not values:
                continue
            value = values[0].val
            gradient = torch.zeros_like(value) if value.grad is None else value.grad
            for parent in range(len(self.batch)):
                slots = ((nodes[parent, :width] == index) & (signs[parent, :width] != 0)).nonzero().flatten()
                beta[parent, 0, slots] = value[parent, :len(slots)]
                beta_grad[parent, 0, slots] = gradient[parent, :len(slots)]
        self.steps.append({'alpha': alpha, 'alpha_grad': alpha_grad, 'beta': beta.detach().cpu(), 'beta_grad': beta_grad.detach().cpu(), 'lower': self.lower})
        return original(optimizer, *args, **kwargs)


class NativeSteps:
    # Capture the corresponding native optimizer states without changing its bound or gradient computations.
    def __init__(self):
        # Initialize one observation stream and method restoration context.
        self.steps, self.state, self.lower = [], None, None
        self.stack = ExitStack()
        self.original = optimization_engine.backward

    def __enter__(self):
        # Observe the shared bound function and real Adam steps during a fixed-intermediate replay.
        self.stack.enter_context(patch.object(optimization_engine, 'backward', self.bound))
        self.stack.enter_context(patch.object(torch.optim.Adam, 'step', ObservedMethod(torch.optim.Adam.step, self.step)))
        return self

    def __exit__(self, *args):
        # Restore the unchanged production functions after capturing the first child batch.
        return self.stack.__exit__(*args)

    def bound(self, graph, bounds, objectives, state, *args, **kwargs):
        # Retain the live parameter object and raw bound associated with the upcoming Adam step.
        result = self.original(graph, bounds, objectives, state, *args, **kwargs)
        self.state, self.lower = state, result.lower.detach().cpu().clone()
        return result

    def step(self, original, optimizer, *args, **kwargs):
        # Copy the evaluated alpha and split beta tensors and gradients before their in-place update.
        alpha = {name: value.detach().cpu().clone() for name, value in self.state.slope.items()}
        gradients = {name: (torch.zeros_like(value) if value.grad is None else value.grad).detach().cpu().clone() for name, value in self.state.slope.items()}
        beta = self.state.beta['__activation_splits']
        gradient = torch.zeros_like(beta) if beta.grad is None else beta.grad
        self.steps.append({'alpha': alpha, 'alpha_grad': gradients, 'beta': beta.detach().cpu().clone(), 'beta_grad': gradient.detach().cpu().clone(), 'lower': self.lower})
        return original(optimizer, *args, **kwargs)


def write(output, reference, native, replay, batch):
    # Save reproducible first-batch snapshots and per-step errors restricted to genuinely unstable alpha coordinates.
    path = Path(output)
    torch.save({'reference': reference.steps, 'native': native.steps}, path.with_name(path.stem+'.gradients.pt'))
    with path.with_name(path.stem+'.gradients.tsv').open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('step', 'parameter', 'value_max_error', 'gradient_max_error', 'raw_lower_max_error', 'reference_updates', 'native_updates'))
        for step, (left, right) in enumerate(zip(reference.steps, native.steps)):
            lower_error = float((left['lower']-right['lower']).abs().max())
            for name, activation in zip(replay.names, replay.activations, strict=True):
                mask = ((batch.cache.tensors['lower', name] < 0) & (batch.cache.tensors['upper', name] > 0)).cpu()[:, None]
                values = torch.where(mask, (left['alpha'][activation.name]-right['alpha'][activation.name]).abs(), 0.)
                gradients = torch.where(mask, (left['alpha_grad'][activation.name]-right['alpha_grad'][activation.name]).abs(), 0.)
                writer.writerow((step, activation.name, float(values.max()), float(gradients.max()), lower_error, len(reference.steps), len(native.steps)))
            writer.writerow((step, '__activation_splits', float((left['beta']-right['beta']).abs().max()), float((left['beta_grad']-right['beta_grad']).abs().max()), lower_error, len(reference.steps), len(native.steps)))
