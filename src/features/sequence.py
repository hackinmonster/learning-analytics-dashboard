"""PySpark sequence aggregation for scalable feature engineering."""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from typing import Optional
import pandas as pd


def create_spark_session(
    app_name: str = "learning_analytics",
    master: str = "local[*]",
    driver_memory: str = "2g",
    executor_memory: str = "2g"
) -> SparkSession:
    """
    Create and configure Spark session.
    
    Args:
        app_name: Application name
        master: Spark master URL
        driver_memory: Driver memory allocation
        executor_memory: Executor memory allocation
        
    Returns:
        Configured SparkSession
    """
    spark = SparkSession.builder \
        .appName(app_name) \
        .master(master) \
        .config("spark.driver.memory", driver_memory) \
        .config("spark.executor.memory", executor_memory) \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .getOrCreate()
    
    return spark


def pandas_to_spark(df: pd.DataFrame, spark: SparkSession) -> DataFrame:
    """
    Convert pandas DataFrame to Spark DataFrame.
    
    Args:
        df: Pandas DataFrame
        spark: SparkSession
        
    Returns:
        Spark DataFrame
    """
    return spark.createDataFrame(df)


def create_window_features(
    spark_df: DataFrame,
    window_size: int = 10
) -> DataFrame:
    """
    Create window-based features using PySpark window functions.
    
    Args:
        spark_df: Spark DataFrame with user, skill, timestamp columns
        window_size: Size of rolling window
        
    Returns:
        Spark DataFrame with window features added
    """
    window_spec = Window.partitionBy("userId", "skill") \
        .orderBy("startTime") \
        .rowsBetween(-window_size + 1, 0)
    
    spark_df = spark_df.withColumn(
        "correct_rolling_mean",
        F.avg("correct").over(window_spec)
    )
    
    spark_df = spark_df.withColumn(
        "correct_rolling_sum",
        F.sum("correct").over(window_spec)
    )
    
    spark_df = spark_df.withColumn(
        "time_rolling_mean",
        F.avg("timeTaken").over(window_spec)
    )
    
    spark_df = spark_df.withColumn(
        "hint_rolling_mean",
        F.avg("hintCount").over(window_spec)
    )
    
    cumulative_window = Window.partitionBy("userId", "skill") \
        .orderBy("startTime") \
        .rowsBetween(Window.unboundedPreceding, 0)
    
    spark_df = spark_df.withColumn(
        "cumulative_correct",
        F.sum("correct").over(cumulative_window)
    )
    
    spark_df = spark_df.withColumn(
        "cumulative_attempts",
        F.count("correct").over(cumulative_window)
    )
    
    spark_df = spark_df.withColumn(
        "running_accuracy",
        F.col("cumulative_correct") / F.col("cumulative_attempts")
    )
    
    return spark_df


def create_lag_features(spark_df: DataFrame, lags: list[int] = [1, 2, 3, 5]) -> DataFrame:
    """
    Create lag features for previous problem performance.
    
    Args:
        spark_df: Spark DataFrame
        lags: List of lag periods to create
        
    Returns:
        Spark DataFrame with lag features
    """
    window_spec = Window.partitionBy("userId", "skill") \
        .orderBy("startTime")
    
    for lag in lags:
        spark_df = spark_df.withColumn(
            f"correct_lag_{lag}",
            F.lag("correct", lag).over(window_spec)
        )
        
        spark_df = spark_df.withColumn(
            f"time_lag_{lag}",
            F.lag("timeTaken", lag).over(window_spec)
        )
        
        spark_df = spark_df.withColumn(
            f"hint_lag_{lag}",
            F.lag("hintCount", lag).over(window_spec)
        )
    
    return spark_df


def create_sequence_aggregations(
    spark_df: DataFrame,
    window_size: int = 10
) -> DataFrame:
    """
    Create comprehensive sequence aggregations.
    
    Args:
        spark_df: Spark DataFrame sorted by user, skill, time
        window_size: Window size for rolling features
        
    Returns:
        Spark DataFrame with all sequence features
    """
    spark_df = spark_df.orderBy("userId", "skill", "startTime")
    
    spark_df = create_window_features(spark_df, window_size=window_size)
    spark_df = create_lag_features(spark_df)
    
    problem_window = Window.partitionBy("userId", "problemId")
    
    spark_df = spark_df.withColumn(
        "max_attempt_count",
        F.max("attemptCount").over(problem_window)
    )
    
    spark_df = spark_df.withColumn(
        "total_problem_time",
        F.sum("timeTaken").over(problem_window)
    )
    
    spark_df = spark_df.withColumn(
        "final_correct",
        F.max("correct").over(problem_window)
    )
    
    # Sequence position
    sequence_window = Window.partitionBy("userId", "skill") \
        .orderBy("startTime")
    
    spark_df = spark_df.withColumn(
        "sequence_index",
        F.row_number().over(sequence_window)
    )
    
    return spark_df


def spark_to_pandas(spark_df: DataFrame, limit: Optional[int] = None) -> pd.DataFrame:
    """
    Convert Spark DataFrame to pandas DataFrame.
    
    Args:
        spark_df: Spark DataFrame
        limit: Optional limit on rows to collect
        
    Returns:
        Pandas DataFrame
    """
    if limit:
        return spark_df.limit(limit).toPandas()
    return spark_df.toPandas()


def process_sequences_with_spark(
    df: pd.DataFrame,
    window_size: int = 10,
    app_name: str = "learning_analytics",
    master: str = "local[*]",
    driver_memory: str = "2g",
    executor_memory: str = "2g"
) -> pd.DataFrame:
    """
    Process sequences using PySpark for scalability.
    
    Args:
        df: Pandas DataFrame with action records
        window_size: Window size for rolling features
        app_name: Spark application name
        master: Spark master URL
        driver_memory: Driver memory allocation
        executor_memory: Executor memory allocation
        
    Returns:
        Pandas DataFrame with sequence features
    """
    spark = create_spark_session(
        app_name=app_name,
        master=master,
        driver_memory=driver_memory,
        executor_memory=executor_memory
    )
    
    try:
        spark_df = pandas_to_spark(df, spark)
        spark_df = create_sequence_aggregations(spark_df, window_size=window_size)
        result_df = spark_to_pandas(spark_df)
        
        return result_df
    
    finally:
        spark.stop()
