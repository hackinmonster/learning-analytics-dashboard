"""Streamlit dashboard application."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import yaml
import json

# Page configuration
st.set_page_config(
    page_title="Learning Analytics Dashboard",
    layout="wide"
)

config_path = Path(__file__).parent.parent.parent / "config" / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)

output_dir = Path(__file__).parent.parent.parent / config['data']['output_dir']


@st.cache_data
def load_mastery_speed():
    """Load mastery speed data."""
    path = output_dir / "mastery_speed.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_difficulty_scores():
    """Load difficulty scores."""
    path = output_dir / "difficulty_scores.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_session_quality():
    """Load session quality data."""
    path = output_dir / "session_quality.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_pipeline_summary():
    """Load pipeline summary."""
    path = output_dir / "pipeline_summary.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_resource
def load_bkt_model():
    """Load BKT model for trajectory computation."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.models.bkt import BKTModel
    model_path = output_dir / "bkt_model.pkl"
    if model_path.exists():
        return BKTModel.load(str(model_path))
    return None


@st.cache_data
def load_raw_data_sample(n_rows=100000):
    """Load sample of raw data for trajectory computation."""
    data_path = Path(__file__).parent.parent.parent / config['data']['input_path']
    if data_path.exists():
        try:
            df = pd.read_csv(data_path, nrows=n_rows)
            df['startTime'] = pd.to_numeric(df['startTime'], errors='coerce')
            df = df.dropna(subset=['userId', 'skill', 'startTime'])
            df = df.sort_values(['userId', 'skill', 'startTime'])
            return df
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return None
    return None


def main():
    """Main dashboard application."""
    st.title("Learning Analytics Dashboard")
    st.markdown("Production learning analytics system for mastery estimation and difficulty matching")
    
    mastery_speed = load_mastery_speed()
    difficulty_scores = load_difficulty_scores()
    session_quality = load_session_quality()
    summary = load_pipeline_summary()
    
    if mastery_speed is None or difficulty_scores is None:
        st.error("Data files not found, run the pipeline first: `python scripts/run_pipeline.py`")
        return
    
    st.sidebar.header("Filters")
    
    if mastery_speed is not None:
        user_ids = sorted(mastery_speed['userId'].unique())
        selected_user = st.sidebar.selectbox("Select User", ["All"] + [str(uid) for uid in user_ids[:100]])
    else:
        selected_user = "All"
    
    if mastery_speed is not None:
        skills = sorted(mastery_speed['skill'].unique())
        selected_skill = st.sidebar.selectbox("Select Skill", ["All"] + skills)
    else:
        selected_skill = "All"
    
    tab1, tab2, tab3, tab4 = st.tabs([
        "Mastery Analysis",
        "Difficulty Matching",
        "Learning Gains",
        "Model Performance"
    ])
    
    with tab1:
        st.header("Student Mastery Analysis")
        
        filtered_mastery = mastery_speed.copy()
        if selected_user != "All":
            filtered_mastery = filtered_mastery[filtered_mastery['userId'] == int(selected_user)]
        if selected_skill != "All":
            filtered_mastery = filtered_mastery[filtered_mastery['skill'] == selected_skill]
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Mastery Achievement Rate")
            if len(filtered_mastery) > 0:
                mastery_achieved = filtered_mastery['mastery_achieved'].sum()
                total = len(filtered_mastery)
                pct = (mastery_achieved / total * 100) if total > 0 else 0
                
                fig = go.Figure(data=[
                    go.Bar(x=['Achieved', 'Not Achieved'],
                          y=[mastery_achieved, total - mastery_achieved],
                          marker_color=['#2ecc71', '#e74c3c'])
                ])
                fig.update_layout(title=f"Mastery Status ({pct:.1f}% achieved)",
                                yaxis_title="Count")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No data available for selected filters")
        
        with col2:
            st.subheader("Problems to Mastery Distribution")
            if len(filtered_mastery) > 0:
                achieved = filtered_mastery[filtered_mastery['mastery_achieved'] == True]
                if len(achieved) > 0:
                    fig = px.histogram(achieved, x='problems_to_mastery',
                                     nbins=20,
                                     title="Distribution of Problems Needed to Reach Mastery",
                                     labels={'problems_to_mastery': 'Problems to Mastery', 'count': 'Count'})
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No students reached mastery with current filters")
            else:
                st.info("No data available for selected filters")
        
        st.subheader("Mastery Speed Metrics")
        if len(filtered_mastery) > 0:
            col1, col2, col3, col4 = st.columns(4)
            
            achieved = filtered_mastery[filtered_mastery['mastery_achieved'] == True]
            
            with col1:
                unique_users = filtered_mastery['userId'].nunique()
                users_achieved = achieved['userId'].nunique() if len(achieved) > 0 else 0
                st.metric("User-Skill Pairs Reaching Mastery", 
                         f"{len(achieved)}/{len(filtered_mastery)}",
                         f"{len(achieved)/len(filtered_mastery)*100:.1f}%")
            
            with col2:
                if len(achieved) > 0:
                    avg_problems = achieved['problems_to_mastery'].mean()
                    st.metric("Avg Problems to Mastery", f"{avg_problems:.1f}")
                else:
                    st.metric("Avg Problems to Mastery", "N/A")
            
            with col3:
                if len(achieved) > 0 and achieved['time_to_mastery_hours'].notna().any():
                    avg_time = achieved['time_to_mastery_hours'].mean()
                    st.metric("Avg Time to Mastery", f"{avg_time:.2f} hours")
                else:
                    st.metric("Avg Time to Mastery", "N/A")
            
            with col4:
                avg_final = filtered_mastery['final_mastery'].mean()
                st.metric("Avg Final Mastery", f"{avg_final:.2f}")
            
            st.subheader("Mastery by Skill")
            skill_stats = filtered_mastery.groupby('skill').agg({
                'mastery_achieved': ['sum', 'count', 'mean'],
                'problems_to_mastery': 'mean'
            }).reset_index()
            skill_stats.columns = ['skill', 'achieved', 'total', 'pct_achieved', 'avg_problems']
            skill_stats = skill_stats.sort_values('pct_achieved', ascending=False).head(20)
            
            fig = px.bar(skill_stats, x='skill', y='pct_achieved',
                        title="Mastery Achievement Rate by Skill",
                        labels={'pct_achieved': 'Achievement Rate', 'skill': 'Skill'})
            fig.update_xaxes(tickangle=45)
            st.plotly_chart(fig, use_container_width=True)
            
            st.subheader("Learning Curves")
            bkt_model = load_bkt_model()
            raw_data = load_raw_data_sample()
            
            if bkt_model is not None and raw_data is not None:
                filtered_data = raw_data.copy()
                
                if selected_user != "All":
                    filtered_data = filtered_data[filtered_data['userId'] == int(selected_user)]
                if selected_skill != "All":
                    filtered_data = filtered_data[filtered_data['skill'] == selected_skill]
                
                if len(filtered_data) > 0:
                    try:
                        predictions = bkt_model.predict(filtered_data)
                        filtered_data = filtered_data.copy()
                        filtered_data['mastery_probability'] = predictions.loc[filtered_data.index, 'mastery_probability'].values
                        filtered_data['datetime'] = pd.to_datetime(filtered_data['startTime'], unit='s')
                        
                        filtered_data = filtered_data.dropna(subset=['mastery_probability'])
                        
                        if selected_user != "All" and selected_skill != "All":
                            filtered_data = filtered_data.sort_values('datetime')
                            filtered_data['problem_number'] = range(1, len(filtered_data) + 1)
                            
                            fig = px.line(filtered_data, x='problem_number', y='mastery_probability',
                                        title=f"Learning Curve: User {selected_user} - {selected_skill}",
                                        labels={'mastery_probability': 'Mastery Probability', 'problem_number': 'Problem Number'})
                            fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                                        annotation_text="Mastery Threshold (0.8)")
                            st.plotly_chart(fig, use_container_width=True)
                        
                        elif selected_user != "All":
                            filtered_data = filtered_data.sort_values(['skill', 'datetime'])
                            filtered_data['problem_number'] = filtered_data.groupby('skill').cumcount() + 1
                            
                            curve_data = filtered_data.groupby('problem_number')['mastery_probability'].mean().reset_index()
                            
                            fig = px.line(curve_data, x='problem_number', y='mastery_probability',
                                        title=f"Average Learning Curve: User {selected_user} (averaged across all skills)",
                                        labels={'mastery_probability': 'Average Mastery Probability', 'problem_number': 'Problem Number'})
                            fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                                        annotation_text="Mastery Threshold (0.8)")
                            st.plotly_chart(fig, use_container_width=True)
                        
                        elif selected_skill != "All":
                            filtered_data = filtered_data.sort_values(['userId', 'startTime'])
                            
                            learning_curve_points = []
                            for user_id, user_data in filtered_data.groupby('userId'):
                                user_data = user_data.sort_values('startTime')
                                user_data = user_data.dropna(subset=['mastery_probability'])
                                
                                if len(user_data) > 0:
                                    user_data['attempt_number'] = range(1, len(user_data) + 1)
                                    
                                    for _, row in user_data.iterrows():
                                        if pd.notna(row['mastery_probability']):
                                            learning_curve_points.append({
                                                'attempt_number': row['attempt_number'],
                                                'mastery_probability': row['mastery_probability']
                                            })
                            
                            if learning_curve_points:
                                curve_df = pd.DataFrame(learning_curve_points)
                                curve_data = curve_df.groupby('attempt_number')['mastery_probability'].agg(['mean', 'count']).reset_index()
                                curve_data.columns = ['attempt_number', 'avg_mastery', 'n_students']
                                
                                if len(curve_data) > 0:
                                    fig = px.line(curve_data, x='attempt_number', y='avg_mastery',
                                                title=f"Average Learning Curve: {selected_skill} (averaged across all users)",
                                                labels={'avg_mastery': 'Average Mastery Probability', 'attempt_number': 'Attempt Number on Skill'})
                                    fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                                                annotation_text="Mastery Threshold (0.8)")
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.info("No valid mastery data available for learning curve")
                            else:
                                st.info("No data available for learning curve")
                        
                        else:
                            filtered_data = filtered_data.sort_values(['userId', 'skill', 'startTime'])
                            
                            learning_curve_points = []
                            for (user_id, skill), group in filtered_data.groupby(['userId', 'skill']):
                                group = group.sort_values('startTime')
                                group = group.dropna(subset=['mastery_probability'])
                                
                                if len(group) > 0:
                                    group['attempt_number'] = range(1, len(group) + 1)
                                    
                                    for _, row in group.iterrows():
                                        if pd.notna(row['mastery_probability']):
                                            learning_curve_points.append({
                                                'attempt_number': row['attempt_number'],
                                                'mastery_probability': row['mastery_probability']
                                            })
                            
                            if learning_curve_points:
                                curve_df = pd.DataFrame(learning_curve_points)
                                curve_data = curve_df.groupby('attempt_number')['mastery_probability'].agg(['mean', 'count']).reset_index()
                                curve_data.columns = ['attempt_number', 'avg_mastery', 'n_students']
                                
                                if len(curve_data) > 0:
                                    fig = px.line(curve_data, x='attempt_number', y='avg_mastery',
                                                title="Average Learning Curve: All Users and Skills",
                                                labels={'avg_mastery': 'Average Mastery Probability', 'attempt_number': 'Attempt Number on Skill'})
                                    fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                                                annotation_text="Mastery Threshold (0.8)")
                                    st.plotly_chart(fig, use_container_width=True)
                                else:
                                    st.info("No valid mastery data available for learning curve")
                            else:
                                st.info("No data available for learning curve")
                    except Exception as e:
                        st.warning(f"Could not compute learning curves: {str(e)}")
                else:
                    st.info("No data available for selected filters")
            else:
                st.info("Model or data not available for learning curves")
        else:
            st.info("No data available for selected filters")
    
    with tab2:
        st.header("Difficulty Matching (Goldilocks Effect)")
        
        if summary and 'goldilocks_metrics' in summary:
            metrics = summary['goldilocks_metrics']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Challenge Zone Distribution")
                zones = ['Optimal', 'Too Easy', 'Too Hard']
                percentages = [
                    metrics.get('pct_optimal', 0),
                    metrics.get('pct_too_easy', 0),
                    metrics.get('pct_too_hard', 0)
                ]
                
                fig = px.pie(values=percentages, names=zones,
                           title="Problem Difficulty Distribution",
                           color_discrete_map={'Optimal': '#2ecc71', 'Too Easy': '#f39c12', 'Too Hard': '#e74c3c'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Difficulty vs Performance")
                if difficulty_scores is not None and len(difficulty_scores) > 0:
                    sample_size = min(1000, len(difficulty_scores))
                    sample_df = difficulty_scores.sample(n=sample_size)
                    
                    fig = px.scatter(sample_df, x='difficulty_normalized', y='observed_correctness',
                                   size='n_attempts', hover_data=['problemId'],
                                   title="Problem Difficulty vs Observed Correctness",
                                   labels={'difficulty_normalized': 'Difficulty (normalized)',
                                          'observed_correctness': 'Observed Correctness'})
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No difficulty data available")
            
            st.subheader("Optimal Challenge Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Optimal Zone", f"{metrics.get('pct_optimal', 0):.1f}%")
            with col2:
                st.metric("Too Easy", f"{metrics.get('pct_too_easy', 0):.1f}%")
            with col3:
                st.metric("Too Hard", f"{metrics.get('pct_too_hard', 0):.1f}%")
            with col4:
                st.metric("Avg Match", f"{metrics.get('avg_ability_difficulty_match', 0):.2f}")
            
            if 'performance_by_zone' in metrics:
                st.subheader("Performance by Challenge Zone")
                zone_data = metrics['performance_by_zone']
                zone_df = pd.DataFrame([
                    {'Zone': 'Too Easy', 'Avg Correctness': zone_data.get('too_easy', {}).get('avg_correctness', 0),
                     'Avg Time': zone_data.get('too_easy', {}).get('avg_time', 0),
                     'N Problems': zone_data.get('too_easy', {}).get('n_problems', 0)},
                    {'Zone': 'Optimal', 'Avg Correctness': zone_data.get('optimal', {}).get('avg_correctness', 0),
                     'Avg Time': zone_data.get('optimal', {}).get('avg_time', 0),
                     'N Problems': zone_data.get('optimal', {}).get('n_problems', 0)},
                    {'Zone': 'Too Hard', 'Avg Correctness': zone_data.get('too_hard', {}).get('avg_correctness', 0),
                     'Avg Time': zone_data.get('too_hard', {}).get('avg_time', 0),
                     'N Problems': zone_data.get('too_hard', {}).get('n_problems', 0)}
                ])
                st.dataframe(zone_df, use_container_width=True)
        else:
            st.info("Goldilocks metrics not available in summary")
    
    with tab3:
        st.header("Learning Gains Analysis")
        
        if summary and 'data_summary' in summary:
            data_summary = summary['data_summary']
            
            st.subheader("Overall Statistics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Records", f"{data_summary.get('total_records', 0):,}")
            with col2:
                st.metric("Unique Users", f"{data_summary.get('unique_users', 0):,}")
            with col3:
                st.metric("Unique Skills", data_summary.get('unique_skills', 0))
            with col4:
                correctness = data_summary.get('overall_correctness_rate', 0)
                st.metric("Overall Correctness", f"{correctness:.1%}")
            
            if 'skill_distribution' in data_summary:
                st.subheader("Practice Distribution by Skill")
                skill_dist = pd.DataFrame([
                    {'skill': k, 'count': v} 
                    for k, v in list(data_summary['skill_distribution'].items())[:20]
                ])
                skill_dist = skill_dist.sort_values('count', ascending=False)
                
                fig = px.bar(skill_dist, x='skill', y='count',
                           title="Top 20 Skills by Practice Volume",
                           labels={'count': 'Number of Attempts', 'skill': 'Skill'})
                fig.update_xaxes(tickangle=45)
                st.plotly_chart(fig, use_container_width=True)
            
            if mastery_speed is not None and len(mastery_speed) > 0:
                st.subheader("Learning Efficiency")
                achieved = mastery_speed[mastery_speed['mastery_achieved'] == True]
                if len(achieved) > 0:
                    fig = px.box(achieved, y='problems_to_mastery', x='skill',
                               title="Problems to Mastery by Skill",
                               labels={'problems_to_mastery': 'Problems to Mastery', 'skill': 'Skill'})
                    fig.update_xaxes(tickangle=45)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Summary data not available")
    
    with tab4:
        st.header("Model Performance Metrics")
        
        if summary:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Model Calibration")
                calibration_error = summary.get('calibration_error', None)
                if calibration_error is not None:
                    st.metric("Expected Calibration Error (ECE)", f"{calibration_error:.4f}")
                    st.info("Lower is better. ECE < 0.1 indicates good calibration.")
                else:
                    st.info("Calibration error not available")
            
            with col2:
                st.subheader("Data Quality")
                if 'quality_report' in summary:
                    quality = summary['quality_report']
                    valid_pct = (quality.get('valid_records', 0) / quality.get('total_records', 1)) * 100
                    st.metric("Data Quality", f"{valid_pct:.2f}%",
                             f"{quality.get('invalid_records', 0)} invalid records")
            
            if 'engagement_summary' in summary:
                st.subheader("Engagement Metrics")
                engagement = summary['engagement_summary']
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Disengagement Rate", f"{engagement.get('pct_disengaged', 0):.1f}%")
                with col2:
                    avg_quality = engagement.get('avg_session_quality', 0)
                    st.metric("Avg Session Quality", f"{avg_quality:.2f}")
                with col3:
                    st.metric("Total Sessions", f"{engagement.get('n_sessions', 0):,}")
        else:
            st.info("Model performance metrics not available")


if __name__ == "__main__":
    main()