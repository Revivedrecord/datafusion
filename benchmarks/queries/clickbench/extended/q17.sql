-- Must set for ClickBench hits_partitioned dataset. See https://github.com/apache/datafusion/issues/16591
-- set datafusion.execution.parquet.binary_as_string = true

-- Latest EventTime via ORDER BY DESC LIMIT 1. Standard Q23-Q26 use LIMIT 10,
-- ASC, and a filter, so they do not cover this TopK(fetch=1) shape.
-- See https://github.com/apache/datafusion/issues/17098
SELECT "EventTime"
FROM hits
ORDER BY "EventTime" DESC
LIMIT 1;
