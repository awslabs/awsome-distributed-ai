# Counters and panels

Node counters count every job on a node. The AIM347 dashboard
(`aim347-dashboard.json` in the workshop) has two panels:

- **Lustre**: the write rate of the Lustre clients. Use it for saves that pass
  through those clients. Export the Lustre metric as the panel's description
  says; the dashboard file installs no exporter.
- **EFA**: the rate of `rdma_write_bytes`. Look there for the pause of a
  synchronous save only if your collectives raise that counter (see the
  collective-path skill).

To read them correctly:

1. Check that each line is one node: queries that sum all series without the
   `instance_id` label draw several nodes as one line.
2. Use Grafana's
   [`[$__rate_interval]`](https://archive.grafana.com/docs/grafana/v13.0/datasources/prometheus/template-variables/#use-__rate_interval)
   instead of a fixed range such as `[20s]`, and set each query's **Min step**
   to the longer of the Prometheus scrape interval and the counters' update
   period. A fixed range can miss a rise between two plotted points.
3. Match the save times in the trainer's log with rises in Lustre writes on the
   nodes that saved. A rise does not show that a checkpoint is complete.

Managed alternatives: the
[CloudWatch agent](https://docs.aws.amazon.com/AmazonCloudWatch/latest/monitoring/CloudWatch-Agent-EFA.html)
collects EFA counters, and
[FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/fs-metrics.html)
publishes `DataWriteBytes` in CloudWatch.
