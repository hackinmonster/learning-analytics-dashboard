"""Full pipeline execution script."""

import sys
from pathlib import Path
import yaml
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ingestion import load_raw_data, prepare_sequences, get_data_summary
from src.features.engineering import create_all_features
from src.features.sequence import process_sequences_with_spark
from src.models.bkt import BKTModel
from src.models.pj import PJModel
from src.analysis.mastery import (
    compute_mastery_trajectories,
    compute_mastery_speed,
    compute_learning_curves
)
from src.analysis.difficulty import (
    estimate_problem_difficulty,
    compute_goldilocks_effect,
    compute_optimal_challenge_metrics
)
from src.analysis.engagement import (
    detect_disengagement,
    compute_session_quality,
    compute_engagement_summary
)
from src.evaluation.metrics import (
    compute_learning_gains,
    compute_mastery_speed_metrics
)
from src.evaluation.calibration import compute_calibration


def main():
    """Run full pipeline."""
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    output_dir = Path(__file__).parent.parent / config['data']['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 60)
    print("Learning Analytics Pipeline")
    print("=" * 60)
    
    print("\n[1/8] Loading and validating data...")
    data_path = Path(__file__).parent.parent / config['data']['input_path']
    df, quality_report = load_raw_data(data_path, validate=True)
    print(f"   Loaded {len(df)} records")
    print(f"   Valid records: {quality_report.valid_records}/{quality_report.total_records}")
    
    print("\n[2/8] Preparing sequences...")
    df = prepare_sequences(df)
    
    print("\n[3/8] Creating features...")
    feature_config = config['features']
    df = create_all_features(
        df,
        window_size=feature_config.get('sequence_window', 10),
        session_hours=feature_config.get('time_bins', 24)
    )
    
    print("\n[4/8] Processing sequences with Spark...")
    try:
        spark_config = config.get('spark', {})
        feature_config = config['features']
        df = process_sequences_with_spark(
            df,
            window_size=feature_config.get('sequence_window', 10),
            **spark_config
        )
        print("   Spark processing complete")
    except Exception as e:
        print(f"   Spark processing skipped: {e}")
    
    print("\n[5/8] Training models...")
    bkt_config = config['models']['bkt']
    bkt_model = BKTModel(
        l0_prior=bkt_config['l0_prior'],
        t_prior=bkt_config['t_prior'],
        g_prior=bkt_config['g_prior'],
        s_prior=bkt_config['s_prior'],
        convergence_threshold=bkt_config['convergence_threshold'],
        max_iterations=bkt_config['max_iterations'],
        per_student_skill=bkt_config['per_student_skill']
    )
    bkt_model.fit(df)
    bkt_model.save(str(output_dir / "bkt_model.pkl"))
    print("   BKT model trained and saved")
    
    if config['models']['pj']['enabled']:
        pj_model = PJModel(
            convergence_threshold=config['models']['pj']['convergence_threshold'],
            max_iterations=config['models']['pj']['max_iterations']
        )
        pj_model.fit(df)
        pj_model.save(str(output_dir / "pj_model.pkl"))
        print("   P(J) model trained and saved")
    
    print("\n[6/8] Computing mastery analysis...")
    predictions = bkt_model.predict(df)
    mastery_trajectories = compute_mastery_trajectories(
        df,
        predictions['mastery_probability']
    )
    mastery_speed = compute_mastery_speed(mastery_trajectories)
    mastery_speed.to_csv(output_dir / "mastery_speed.csv", index=False)
    print("   Mastery analysis complete")
    
    print("\n[7/8] Computing difficulty analysis...")
    difficulty_scores = estimate_problem_difficulty(
        df,
        predictions['mastery_probability']
    )
    difficulty_scores.to_csv(output_dir / "difficulty_scores.csv", index=False)
    
    goldilocks_data = compute_goldilocks_effect(
        df,
        predictions['mastery_probability'],
        difficulty_scores.set_index('problemId')['difficulty_score']
    )
    goldilocks_metrics = compute_optimal_challenge_metrics(goldilocks_data)
    print("   Difficulty analysis complete")
    
    print("\n[8/8] Computing engagement analysis...")
    disengagement_data = detect_disengagement(df)
    session_quality = compute_session_quality(df)
    engagement_summary = compute_engagement_summary(df, disengagement_data)
    session_quality.to_csv(output_dir / "session_quality.csv", index=False)
    print("   Engagement analysis complete")
    
    print("\n[Evaluation] Computing evaluation metrics...")
    learning_gains = compute_learning_gains(df, mastery_trajectories)
    calibration = compute_calibration(
        predictions['mastery_probability'],
        df['correct']
    )
    print(f"   Calibration error (ECE): {calibration['ece']:.4f}")
    print(f"   Learning gains computed")
    
    summary = {
        'data_summary': get_data_summary(df),
        'quality_report': quality_report.dict(),
        'engagement_summary': engagement_summary,
        'goldilocks_metrics': goldilocks_metrics,
        'calibration_error': calibration['ece']
    }
    
    import json
    with open(output_dir / "pipeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\n" + "=" * 60)
    print("Pipeline complete! Results saved to:", output_dir)
    print("=" * 60)


if __name__ == "__main__":
    main()
