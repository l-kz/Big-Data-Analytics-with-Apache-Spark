# Task 2
# question 1 
import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import to_timestamp, to_date, year, month, col, when, countDistinct, count, sum as spark_sum, avg, lag,  explode, split, regexp_replace, trim
from pyspark.sql.window import Window
spark = SparkSession.builder.appName("Task2").getOrCreate()
# env
my_bucket = os.environ['BUCKET_NAME']

# loading datasets:
# books rating csv
ratings_df = spark.read.csv(
    "s3a://module-big-data-processing/AmazonBooks/Books_rating.csv",
    header=True,
    inferSchema=True
)

# books data csv
data_df = spark.read.csv(
    "s3a://module-big-data-processing/AmazonBooks/books_data.csv",
    header=True,
    inferSchema=True
)

# display schemas
ratings_df.printSchema()
data_df.printSchema()

# cleaning
# Replace null categories in books data.csv with "Other"
data_df = data_df.fillna({"categories": "Other"})

#  Remove rows from Books rating.csv where review time is invalid (e.g. -1).
ratings_df = ratings_df.filter(col("review_time") != -1)

# print
total_reviews = ratings_df.count()
distinct_users = ratings_df.select(countDistinct("user_id")).collect()[0][0]
distinct_books = ratings_df.select(countDistinct("id")).collect()[0][0]

print("Total reviews:", total_reviews)
print("Distinct users:", distinct_users)
print("Distinct books:", distinct_books)

# question 2
# Convert review time to Spark timestamp format.

ratings_df = ratings_df.withColumn(
    "review_time_timestamp",
    to_timestamp("review_time")
)
# Create a new column formatted as YYYY-MM-DD.
ratings_df = ratings_df.withColumn(
    "date",
    to_date("review_time_timestamp")
)

# Sort the dataset by date.

# extract: Year Month
ratings_df = ratings_df.withColumn("year", year("review_time_timestamp"))
ratings_df = ratings_df.withColumn("month", month("review_time_timestamp"))

#  Create a new column that categorizes the time of rating into:
#– Early Year (January–June)
#– Late Year (July–December)
ratings_df = ratings_df.withColumn(
    "year_time",
    when(col("month") <= 6, "Early Year").otherwise("Late Year")
)
ratings_df = ratings_df.orderBy("date")
ratings_df = ratings_df.withColumn(
    "half_year",
    when(col("month") <= 6, "Early Year").otherwise("Late Year")
)

# Show 10 sample rows.
ratings_df.select(
    "id", "user_id", "review_time", "review_time_timestamp",
    "date", "year", "month", "year_time"
).show(10, truncate=False)

# question 3
#Create a new rating band column
ratings_df = ratings_df.withColumn(
    "rating_band",
    when(col("review_score") <= 2, "Low")
    .when(col("review_score") <= 4, "Medium")
    .otherwise("High")
)
#Group by rating band
# compute  total number of reviews, number of distinct users, number of distinct books, percentage of total reviews
total_reviews = ratings_df.count()
q3_df = ratings_df.groupBy("rating_band").agg(
    count("*").alias("total_reviews"),
    countDistinct("user_id").alias("distinct_users"),
    countDistinct("id").alias("distinct_books")
)
# percentage
q3_df = q3_df.withColumn(
    "review_percentage",
    col("total_reviews") / total_reviews * 100
)
# Compute the average number of reviews per user within each rating band.
# avg reviews per user
user_reviews = ratings_df.groupBy("user_id", "rating_band").count()

avg_reviews = user_reviews.groupBy("rating_band").agg(
    (spark_sum("count") / count("user_id")).alias("avg_reviews_per_user")
)

# Sort the results by total reviews descending
q3_df = q3_df.join(avg_reviews, "rating_band")
q3_sort = q3_df.orderBy(col("total_reviews").desc())
# show
q3_sort.show(truncate=False)
# csv 
q3_sort.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q3/",
    header=True,
    mode="overwrite"
)

# question 4 
# Here half year category refers to Early Year for months 1–6, Late Year for months 7–12 computed in Q2.
ratings_df = ratings_df.withColumn(
    "half_year",
    when(col("month") <= 6, "Early Year").otherwise("Late Year")
)
# Group by year and half year and compute:
q4_df = ratings_df.groupBy("year", "half_year").agg(
    count("*").alias("total_reviews"),
    avg("review_score").alias("avg_review_score")
)
# – total number of reviews
year_df = ratings_df.groupBy("year").agg(
    count("*").alias("total_reviews")
)
#– average review score
# Separately, aggregate total reviews by year and, using a window function over year, compute:
# – year-on-year change in review count
# – year-on-year percentage growth in review count
window_spec = Window.orderBy("year")

year_df = year_df.withColumn(
    "prev_year_reviews",
    lag("total_reviews").over(window_spec)
)

year_df = year_df.withColumn(
    "year_on_year_change",
    col("total_reviews") - col("prev_year_reviews")
)

year_df = year_df.withColumn(
    "year_on_year_growth_pct",
    (col("year_on_year_change") / col("prev_year_reviews")) * 100
)
#  Identify:
#– the year with the highest review activity
q4_df.orderBy("year", "half_year").show(10, truncate=False)
year_df.orderBy("year").show(10, truncate=False)
highest_activity = year_df.orderBy(col("total_reviews").desc()).limit(1)
#– the year with the largest percentage growth in review count
highest_growth = year_df.orderBy(col("year_on_year_growth_pct").desc()).limit(1)
# show 10
highest_activity.show()
highest_growth.show()
# csv
q4_df.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q4_halfyear/",
    header=True,
    mode="overwrite"
)

year_df.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q4_yearly/",
    header=True,
    mode="overwrite"
)

# question 5
#Group by categories and compute:total number of reviews, average review score, number of distinct users, number of distinct books
# join ratings to data
# get rid of duplicate id
joined_df = ratings_df.join(
    data_df,
    ratings_df["id"] == data_df["id"],
    "inner"
).drop(data_df["id"])

# splititingadn cleaning categories
clean_df = joined_df.withColumn(
    "category_array",
    split(
        regexp_replace(col("categories"), "[\\[\\]' ]", ""),
        ","
    )
)
# exploding categories
exploded_df = clean_df.withColumn(
    "category",
    explode(col("category_array"))
)

exploded_df = exploded_df.withColumn(
    "category",
    trim(col("category"))
)
# removing empty cats
exploded_df = exploded_df.filter(col("category") != "")

# reviews per book
q5_df = exploded_df.groupBy("category").agg(
    count("*").alias("total_reviews"),
    avg("review_score").alias("avg_review_score"),
    countDistinct("user_id").alias("distinct_users"),
    countDistinct("id").alias("distinct_books")
)
q5_df = q5_df.withColumn(
    "reviews_per_book",
    col("total_reviews") / col("distinct_books")
)

#sort and hsow
q5_df = q5_df.orderBy(col("total_reviews").desc())

q5_df.show(10, truncate=False)
# csv
q5_df.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q5/",
    header=True,
    mode="overwrite"
)

# question 6
# Group by title
joined_df = ratings_df.join(
    data_df,
    ratings_df["id"] == data_df["id"],
    "inner"
)
# Total number of reviews. Average review score. number of distinct users.
q6_df = joined_df.groupBy("title").agg(
    count("*").alias("total_reviews"),
    avg("review_score").alias("avg_review_score"),
    countDistinct("user_id").alias("distinct_users")
)
# Filter to books with at least 50 reviews
q6_df = q6_df.filter(col("total_reviews") >= 50)
# Sort by average review score in descending order. For ties, sort by total number of reviews
q6_df = q6_df.orderBy(
    col("avg_review_score").desc(),
    col("total_reviews").desc()
)
#in descending order.
# Identify top 10 books by average score
top10_books = q6_df.limit(10)

top10_books.show(truncate=False)
top10_books.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q6/",
    header=True,
    mode="overwrite"
)

# question 7
# Group by user id 
reviewer_activity = ratings_df.groupBy("user_id").agg(
    count("*").alias("total_reviews")
)
# categorise
#count number of reviews per user
# Create a new column categories
# Frequent Reviewers (> 50 reviews)
# Infrequent Reviewers (≤ 50 reviews
reviewer_activity = reviewer_activity.withColumn(
    "reviewer_type",
    when(col("total_reviews") > 50, "Frequent Reviewer")
    .otherwise("Infrequent Reviewer")
)


#  Identify 10 most active reviewers
top10_reviewers = reviewer_activity.orderBy(col("total_reviews").desc()).limit(10)

top10_reviewers.show(truncate=False)

#  Count number of Frequent vs Infrequent reviewers.
reviewer_num = reviewer_activity.groupBy("reviewer_type").agg(
    count("*").alias("num_users")
)

reviewer_num.show()

top10_reviewers.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q7_top_reviewers/",
    header=True,
    mode="overwrite"
)

reviewer_num.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q7_distribution/",
    header=True,
    mode="overwrite"
)
# 7b
# Group by categories
joined_df = ratings_df.join(
    data_df,
    ratings_df["id"] == data_df["id"],
    "inner"
)
# Number of distinct reviewers
# similar to question 5 df
clean_df = joined_df.withColumn(
    "category_array",
    split(regexp_replace(col("categories"), "[\\[\\]' ]", ""), ",")
)

exploded_df = clean_df.withColumn("category", explode("category_array"))

exploded_df = exploded_df.withColumn("category", trim(col("category")))

exploded_df = exploded_df.filter(col("category") != "")

# category
category_reviewers = exploded_df.groupBy("category").agg(
    countDistinct("user_id").alias("distinct_reviewers")
)
# Identify the Top 5 categories by number of distinct reviewers
top5_categories = category_reviewers.orderBy(
    col("distinct_reviewers").desc()
).limit(5)

top5_categories.show(truncate=False)

#csv 
top5_categories.write.csv(
    f"s3a://{my_bucket}/task2/output/task2_q7_categories/",
    header=True,
    mode="overwrite"
)