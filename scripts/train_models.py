"""Script to train BKT and P(J) models."""

import sys
from pathlib import Path
import yaml
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.ingestion import load_raw_data, prepare_sequences
from src.features.engineering import create_all_features
from src.models.bkt import BKTModel
from src.models.pj import PJModel


def main():
    """Train models on data."""
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    print("Loading data...")
    data_path = Path(__file__).parent.parent / config['data']['input_path']
    df, quality_report = load_raw_data(data_path, validate=True)
    print(f"Loaded {len(df)} records")
    print(f"Quality: {quality_report.valid_records}/{quality_report.total_records} valid")
    
    print("Preparing sequences...")
    df = prepare_sequences(df)
    
    print("Creating features...")
    feature_config = config['features']
    df = create_all_features(
        df,
        window_size=feature_config.get('sequence_window', 10),
        session_hours=feature_config.get('time_bins', 24)
    )
    
    print("Training BKT model...")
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
    
    output_dir = Path(__file__).parent.parent / config['data']['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)
    bkt_model.save(str(output_dir / "bkt_model.pkl"))
    print(f"Saved BKT model to {output_dir / 'bkt_model.pkl'}")
    
    if config['models']['pj']['enabled']:
        print("Training P(J) model...")
        pj_model = PJModel(
            convergence_threshold=config['models']['pj']['convergence_threshold'],
            max_iterations=config['models']['pj']['max_iterations']
        )
        pj_model.fit(df)
        
        pj_model.save(str(output_dir / "pj_model.pkl"))
        print(f"Saved P(J) model to {output_dir / 'pj_model.pkl'}")
    
    print("Training complete!")


if __name__ == "__main__":
    main()
