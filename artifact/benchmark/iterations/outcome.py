def normalized(run):
    # Preserve raw solver labels while giving equivalent terminal outcomes a common interpretation.
    raw_status = run.final.cells.get('status', '') or run.metadata.get('status', '')
    raw_reason = run.metadata.get('reason', '')
    aliases = {'unsat': ('unsat', 'complete'), 'sat': ('sat', 'witness'),
               'timeout': ('unknown', 'timeout'), 'unknown': ('unknown', raw_reason or 'unspecified'),
               'early_stop': ('unknown', 'early_stop'), 'restart': ('unknown', 'restart'),
               'invalid_cex': ('error', 'invalid_cex'), 'error': ('error', raw_reason or 'error')}
    terminal = run.final.event == 'final' or bool(run.metadata.get('status'))
    outcome, reason = aliases.get(raw_status, ('incomplete', 'trace_incomplete')) if terminal else ('incomplete', 'trace_incomplete')
    return {'raw_status': raw_status, 'raw_reason': raw_reason, 'outcome': outcome, 'termination_reason': reason}
