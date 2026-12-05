# Kubernetes Autoscaling Engineering Guide

## Horizontal Pod Autoscaler (HPA)
The Kubernetes Horizontal Pod Autoscaler automatically scales the number of pods in a Deployment, ReplicaSet, or StatefulSet based on observed CPU utilization, memory usage, or custom application metrics.
- **Default sync period:** The HPA controller checks metrics every 15 seconds (`--horizontal-pod-autoscaler-sync-period`).
- **Stabilization window:** Scale-down operations default to a 300-second (5-minute) stabilization window (`stabilizationWindowSeconds: 300`) to prevent pod thrashing during fluctuating traffic. Scale-up defaults to 0 seconds for rapid responsiveness.
- **Target calculation:** `desiredReplicas = ceil[currentReplicas * (currentMetricValue / desiredMetricValue)]`. Changes within a 10% tolerance band (`--horizontal-pod-autoscaler-tolerance=0.1`) are ignored.

## Vertical Pod Autoscaler (VPA) & KEDA
- **VPA** adjusts container `requests` and `limits` automatically. Running VPA in `Auto` mode on CPU/memory simultaneously with an HPA targeting CPU/memory is discouraged because both controllers will fight over scaling decisions.
- **KEDA (Kubernetes Event-Driven Autoscaling)** extends HPA with 60+ event scalers (Kafka lag, SQS queue depth, Prometheus queries, Redis lists) and supports scaling workloads down to zero replicas when idle.
