# NovaCloud Operations Policy & SLA Standards

## 1. Service Level Agreements (SLAs) & Incident Response
- **Tier-0 Critical Production Outages (SEV-1):** Maximum acknowledgment time is **5 minutes**, mitigation/rollback SLA is **30 minutes**, and post-incident root-cause analysis (RCA) is mandatory within **24 hours**.
- **High-Priority Degradation (SEV-2):** Maximum acknowledgment time is **15 minutes**, and resolution target is **4 hours**.
- **Uptime Commitment:** NovaCloud Enterprise Control Plane guarantees **99.99% monthly availability**, with automatic multi-region DNS failover triggered after **3 consecutive health-check failures** across 45 seconds.

## 1.1 SLA Credit Schedule & Monthly Availability Credits
If monthly uptime falls below the **99.99%** commitment, eligible enterprise accounts receive the following monthly invoice credit schedule:
- **99.0% – 99.98% uptime:** **10%** monthly credit
- **98.0% – 98.99% uptime:** **25%** monthly credit
- **< 98.0% uptime:** **50%** monthly credit

## 2. Deployment & Change Freeze Windows
- **Production Deployment Freeze:** All non-emergency production deployments are frozen every **Friday 18:00 UTC through Monday 06:00 UTC**, and during the final **5 business days of each fiscal quarter**.
- **Canary Rollout Requirement:** Every production service update must deploy to a **5% canary slice** for at least **20 minutes** with error rate `< 0.2%` and p99 latency `< 250ms` before promoting to 100% traffic.
- **Emergency Hotfix Override:** Requires dual sign-off from the On-Call Incident Commander and a Principal SRE, plus automated rollback hooks enabled.

## 3. Backup, Recovery & Retention Policy
- **Recovery Point Objective (RPO):** **5 minutes** for transactional PostgreSQL clusters via continuous WAL archiving; **1 hour** for analytical object buckets.
- **Recovery Time Objective (RTO):** **15 minutes** for Tier-0 services.
- **Retention:** Encrypted daily snapshots must be retained for **35 days**, and quarterly compliance snapshots for **7 years** under SOX and SOC 2 Type II controls.

## 4. Compute Quotas & Autoscaling Guardrails
- **CPU / Memory Reservation:** Production Kubernetes workloads must specify explicit `requests` and `limits`, maintaining at least **25% headroom** per availability zone for N+1 failover capacity.
- **Scale-Down Cooldown:** Horizontal Pod Autoscalers on NovaCloud stateful proxies must enforce a **300-second** stabilization window to avoid connection-pool churn.
- **API Cost & Rate Controls:** Unauthenticated burst traffic is capped at **120 requests/minute** per IP, while authenticated tenant LLM inference pipelines enforce per-request budget caps and automatic tier escalation only below **0.78 confidence**.
