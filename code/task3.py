# Task 3
# Question 1


import os
from pyspark.sql.functions import col, desc, count, expr
from pyspark.sql.functions import expr, array_repeat, explode, lit
from pyspark.sql import Row, SparkSession
spark = SparkSession.builder.appName("Task3").getOrCreate()
from graphframes import GraphFrame
from pyspark import StorageLevel

my_bucket = os.environ['BUCKET_NAME']
spark.sparkContext.setCheckpointDir(
    f"s3a://{my_bucket}/task3/checkpoints/"
)
# Load all 2023 monthly Yellow Taxi CSV files into a single DataFrame#
# Select necessary columns:

# loading NYC Yellow Taxi 2023 dataset, stored in monthly CSV files
trips_df = spark.read.csv(
    "s3a://module-big-data-processing/nyc_taxi/yellow_tripdata/2023/*.csv",
    header=True,
    inferSchema=True
)
# taxi Zone metadata
zones_df = spark.read.csv(
    "s3a://module-big-data-processing/nyc_taxi/taxi_zone_lookup.csv",
    header=True,
    inferSchema=True
)

# Select necessary columns:
# PULocationID, DOLocationID, trip_distance, total_amount
# Zone lookup: LocationID, Borough, Zone, service_zone
trips_df = trips_df.select(
    "PULocationID",
    "DOLocationID",
    "trip_distance",
    "total_amount"
)

zones_df = zones_df.select(
    "LocationID",
    "Borough",
    "Zone",
    "service_zone"
)

#Data Cleaning:
#cast PULocationID, DOLocationID, and LocationID to integers
trips_df = trips_df.withColumn("PULocationID", col("PULocationID").cast("int"))
trips_df = trips_df.withColumn("DOLocationID", col("DOLocationID").cast("int"))
zones_df = zones_df.withColumn("LocationID", col("LocationID").cast("int"))

#drop trip rows with null pickup/dropoff IDs
trips_df = trips_df.dropna(subset=["PULocationID", "DOLocationID"])

# Vertices DataFrame: id = LocationID, Borough, Zone, service zone
vertices = zones_df.withColumnRenamed("LocationID", "id")
# Edges DataFrame: src = PULocationID, dst = DOLocationID, trip_distance,total_amount
edges = trips_df.select(
    col("PULocationID").alias("src"),
    col("DOLocationID").alias("dst"),
    col("trip_distance"),
    col("total_amount")
)


#Create GraphFrame: g = GraphFrame(vertices, edges)
g = GraphFrame(vertices, edges)

# show 10 vertices and edges rows
vertices.show(10, truncate=False)
edges.show(10, truncate=False)

#printing table
table_df = spark.createDataFrame([
    Row(metric="Raw trip count", value=trips_df.count()),
    Row(metric="Number of vertices", value=vertices.count()),
    Row(metric="Number of edges", value=edges.count())
])

table_df.show(truncate=False)

# question 2 a
# Compute number of connected components.
# id and component id
components = g.connectedComponents()
number_components = components.select("component").distinct().count()
print("Number of connected components:", number_components)
#  Report top 5 component sizes
# calc size first
component_sizes = components.groupBy("component") \
    .count() \
    .withColumnRenamed("count", "size") \
    .orderBy(col("size").desc())

# top5
print("\ntop 5:")
top5 = component_sizes.limit(5)
top5.show(truncate=False)


# csv
component_sizes.write.csv(
    f"s3a://{my_bucket}/task3/output/task3_q2_components/",
    header=True,
    mode="overwrite"
)

# question 2b
# Compute: in-degree, out-degree, total degree
# in-degree
in_degree = g.inDegrees

# out-degree
out_degree = g.outDegrees

# total degree
total_degree = g.degrees

#  Compute the number of triangles passing through each vertex
triangles = g.triangleCount(storage_level=StorageLevel.MEMORY_AND_DISK)
print(triangles)

# joining triangles and degrees
degree_df = total_degree \
    .join(in_degree, "id", "left") \
    .join(out_degree, "id", "left") \
    .fillna(0)

triangle_df = triangles.select(
    col("id"),
    col("count").alias("triangle_count")
)
final_df = degree_df.join(triangle_df, "id", "left").fillna(0)


# Top 10 zones by total degree
top_degree = final_df.orderBy(col("degree").desc()).limit(10)
top_degree.show(truncate=False)

# Top 10 zones by triangle count
top_triangles = final_df.orderBy(col("triangle_count").desc()).limit(10)
top_triangles.show(truncate=False)

# question 3
# Select two zones
# manhattan
start_zone = 162   
# JFK Airport
goal_zone = 132    
# construct a filtered graph using only trips that satisfy
# trip distance > 0 and total amount > 0.
filtered_edges = edges.filter(
    (col("trip_distance").cast("double") > 0) &
    (col("total_amount").cast("double") > 0)
)




filtered_graph = GraphFrame(vertices, filtered_edges)

# Run GraphFrames BFS to find a path from start to goal with up to depth four
bfs_path = filtered_graph.bfs(
    fromExpr=f"id = {start_zone}",
    toExpr=f"id = {goal_zone}",
    maxPathLength=4
)

bfs_path.show(truncate=False)

# Use shortestPaths with goal
shortest_paths = filtered_graph.shortestPaths(landmarks=[goal_zone])
shortest_paths.show(10, truncate=False)


# question 4a
# Construct a deduplicated route graph
dedup_edges = edges.select("src", "dst").distinct()
graph_dedup = GraphFrame(vertices, dedup_edges)
# Apply GraphFrame PageRank
# resetProbability = 0.15, tol = 0.01
pagerank_results = graph_dedup.pageRank(
    resetProbability=0.15,
    tol=0.01
)
#  Show Top 10 zones.
top10_zones = pagerank_results.vertices \
    .orderBy(col("pagerank").desc()) \
    .select("id", "pagerank", "Borough", "Zone") \
    .limit(10)

top10_zones.show(truncate=False)
top10_zones.write.mode("overwrite").csv(
    f"s3a://{my_bucket}/task3/output/task3_q4a/", header=True
)
# question 4b
# route frequency as the number of trips for each (src, dst) pair
route_freq = edges.groupBy("src", "dst").agg(
    count("*").alias("weight")
)
# Use trip frequency to construct an alternative graph representation of the taxi network
# capping weigh to 10
route_freq_capped = route_freq.withColumn(
    "weight_capped",
    (col("weight") / 1000).cast("int") + 1
)
# exploding to repaet edges
weighted_edges = route_freq_capped.withColumn(
    "dummy",
    explode(array_repeat(lit(1), col("weight_capped")))
).select("src", "dst")


weighted_graph = GraphFrame(vertices, weighted_edges)
# Apply PageRank and compare



pagerank_weighted = weighted_graph.pageRank(
    resetProbability=0.15,
    tol=0.01
)

# compare top 10

top10_weighted = pagerank_weighted.vertices \
    .orderBy(desc("pagerank")) \
    .select("id", "Zone", "Borough", "pagerank") \
    .limit(10)
top10_weighted.show(truncate=False)

top10_weighted.write.mode("overwrite").csv(
    f"s3a://{my_bucket}/task3/output/task3_q4b/",
    header=True
)


# question 5
# Apply Label Propagation algorithm, gives id and label
communities = g.labelPropagation(maxIter=5)

communities.show(10, truncate=False)
# Join results with Borough metadata.
# Number of detected communities
number_communities = communities.select("label").distinct().count()
print(f"===== Q5: NUMBER OF COMMUNITIES: {number_communities} =====")
print("Number of communities:", number_communities)
# Top 5 largest communities
community_sizes = communities.groupBy("label") \
    .count() \
    .withColumnRenamed("count", "size") \
    .orderBy(col("size").desc())

top5_largest = community_sizes.limit(5)

top5_largest.show(truncate=False)
# Report the top 5 zones
# Join results with Borough metadata.
community_borough = communities.join(
    vertices.select("id", "Zone", "Borough", "service_zone"),
    on="id",
    how="left"
)

community_borough.show(10, truncate=False)
borough_composition = community_borough.groupBy(
    community_borough["label"],
    community_borough["Borough"]
).count() \
 .orderBy(col("label"), col("count").desc())
borough_composition.show(50, truncate=False)

spark.stop()