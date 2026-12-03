# TODO

## Stop / cancel a running question: shared state for more than one ECS task

The first implementation (`feature/stop-query`) keeps running questions in an **in-memory cancellation registry**
inside the backend process. That is correct only while the chatbot ECS service runs **one task**
(desired count = 1, no autoscaling), which is the deployment decided on 2026-12-03.

When the service needs more than one ECS task, a stop request can reach a different task than the one answering
the question, and the in-memory registry cannot cancel it. Before scaling out:

- [ ] Introduce Redis (or other shared state) for cancellation: the stop request records "cancel <caller, request_id>"
      in the shared store, and the task running that question watches for it (pub/sub or a short poll) and cancels.
- [ ] Move the other per-process state to the same shared store at the same time: the failure cache and the
      per-caller name cache (conversation memory is already shared in MongoDB).
- [ ] Until then, keep the ECS service at desired count = 1 and autoscaling off.
