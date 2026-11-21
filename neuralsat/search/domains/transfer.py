from beartype import beartype
import torch


@beartype
def copy_host(target, source, pin):
    # Complete a bounded device-to-host copy before exposing pageable queue memory.
    if source.device.type != 'cuda' or not pin:
        target.copy_(source)
        return
    staging = torch.empty_like(target, pin_memory=True)
    staging.copy_(source, non_blocking=True)
    torch.cuda.current_stream(source.device).synchronize()
    target.copy_(staging)


@beartype
def gather(column, indices, device, settings):
    # Transfer bounded pinned chunks while retaining only the requested device batch.
    if device.type == 'cpu':
        return column.read(indices)
    output = torch.empty((indices.numel(), *column.features), dtype=column.dtype, device=device)
    rows = column.row_limit(settings.domain_transfer_bytes)
    for start in range(0, indices.numel(), rows):
        selected = indices[start:start+rows]
        staging = torch.empty((selected.numel(), *column.features), dtype=column.dtype,
                              pin_memory=settings.domain_pin_memory)
        column.read(selected, staging)
        output[start:start+selected.numel()].copy_(staging, non_blocking=settings.domain_pin_memory)
        if settings.domain_pin_memory:
            torch.cuda.current_stream(device).synchronize()
    return output
