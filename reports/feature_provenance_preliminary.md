# Preliminary label and feature provenance

## Prediction point

The intended prediction point is order placement. Feature availability is
an assumption to verify against a real operational source, not established
by recomputation alone.

## Labels

`delay_min` is the source `Time_taken(min)` minus a synthetic promised ETA.
SLA breach means `delay_min > 10`. The source duration's start event has
not been verified. Therefore these are provisional research labels, not
verified real-world SLA outcomes.

## Candidate inputs

Distance, synthetic promised ETA, placement-time calendar fields,
restaurant and zone keys, and earlier-order rolling counts are candidates.
Their source availability and operational consistency at placement remain
unverified. Rolling counts exclude equal timestamps, and a future-row audit
did not change earlier counts. This does not establish data provenance.

## Timestamps and synthetic records

Pickup times earlier than placement are assigned to the next day by
assumption; some could instead be source errors. Synthetic prep logs use
pickup information, and fictional rider pings assume a placement-based
duration. Neither should be treated as a placement-time input or proof of
the duration definition.

## Evaluation status

Validation dates have been reused for experimentation. The test split was
inspected for aggregate labels and consistency, but no test model-performance
evaluation has been run. No preliminary model is promoted or API-connected.
Source clarification and feature availability checks remain open.
