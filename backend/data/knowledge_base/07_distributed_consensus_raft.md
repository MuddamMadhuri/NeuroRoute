# Distributed Consensus with the Raft Protocol

Raft decomposes distributed consensus into three cleanly separated subproblems: Leader Election, Log Replication, and Safety.

## Leader Election
- Nodes start as **Followers**. If a follower receives no `AppendEntries` heartbeat before its randomized election timeout (typically 150ms–300ms), it transitions to **Candidate**, increments its current `term`, votes for itself, and sends `RequestVote` RPCs to peers.
- A candidate wins the election if it receives votes from a strict majority (`floor(N/2) + 1`) of nodes in the cluster for that term. Randomized timeouts minimize split-vote livelocks.

## Log Replication & Safety
- Only the **Leader** accepts client write commands, appends them to its local log, and replicates them via `AppendEntries` RPCs.
- Once a majority of followers acknowledge an entry from the leader's current term, the entry is marked **committed** and applied to the state machine.
- **Leader Completeness Property:** A candidate whose log is less up-to-date than a majority of voters cannot win an election (checked via `lastLogTerm` and `lastLogIndex`), guaranteeing committed entries are never lost across leader failovers.
