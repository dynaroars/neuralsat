from beartype import beartype
import torch
from .paired import coordinates, relu_envelope
from .substitution import substitute


@beartype
def eliminate(form, graph, index, distances, settings):
    # Eliminate one ReLU frontier while preserving every residual dependency in the polynomial.
    prior = graph.bounds[:index+1]
    before, after = graph.preactivation[index], graph.bounds[index+1]
    weight, bias = graph.weights[index], graph.biases[index]
    incoming = distances[:index+1]
    pre_distance = torch.cat(incoming, -1) @ weight.abs().T
    coefficients, first, second, error = relu_envelope(before, after, pre_distance,
                                                       distances[index+1], settings.diffpoly_curvature,
                                                       form.linear.shape[1])
    previous = sum(value.lower[0].numel() for value in prior)
    width = after.lower[0].numel()
    total = previous+width
    # Preserve previous means and differences and substitute the last activation's paired envelopes.
    mapping = torch.cat((torch.arange(previous, total, device=weight.device),
                         torch.arange(total+previous, 2*total, device=weight.device)))
    identity = torch.arange(2*total, device=weight.device)
    terms = form.linear.new_zeros(*form.linear.shape, coefficients.shape[-1])
    terms[..., 0] = 1
    first_indices = torch.full((2*total, coefficients.shape[-1]), -1, device=weight.device, dtype=torch.long)
    second_indices = torch.full_like(first_indices, -1)
    first_indices[:, 0] = identity
    translated_first = torch.where(first >= 0, mapping[first.clamp(min=0)], first)
    translated_second = torch.where(second >= 0, mapping[second.clamp(min=0)], second)
    terms[..., mapping, :] = coefficients
    first_indices[mapping], second_indices[mapping] = translated_first, translated_second
    errors = form.linear.new_zeros(form.linear.shape[0], 1, 2*total)
    errors[..., mapping] = error
    form = substitute(form, terms, first_indices, second_indices, errors, 2*total)
    # Replace the introduced preactivation with its exact affine map from the remaining frontiers.
    middle = torch.cat([coordinates(value)[0] for value in prior], -1)
    radius = torch.cat([coordinates(value)[1] for value in prior], -1)
    distance = torch.cat(incoming, -1)
    pre_middle, pre_radius = coordinates(before)
    pre_radius = torch.where(pre_radius > 0, pre_radius, 1.)
    pre_scale = torch.where(pre_distance > 0, pre_distance, 1.)
    transform = form.linear.new_zeros(middle.shape[0], 2*total, 2*previous)
    diagonal = torch.arange(previous, device=weight.device)
    transform[:, diagonal, diagonal] = 1
    transform[:, total+diagonal, previous+diagonal] = 1
    transform[:, previous:total, :previous] = weight[None]*radius[:, None]/pre_radius[:, :, None]
    transform[:, total+previous:, previous:] = weight[None]*distance[:, None]/pre_scale[:, :, None]
    shift = form.linear.new_zeros(middle.shape[0], 2*total)
    shift[:, previous:total] = (middle @ weight.T+bias-pre_middle)/pre_radius
    return form.affine(transform, shift).prune(settings.polynomial_terms)
