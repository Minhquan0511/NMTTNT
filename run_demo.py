#!/usr/bin/env python3
"""
Demo script for the full pipeline.
"""

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing.image_processor import ImageProcessor, create_sample_dataset
from src.ml_pipeline import MLPipeline, SeedExperiment
from src.visualization import ResultVisualizer, DemoPresenter
from config import ALGORITHM_PARAMS, RANDOM_SEED, DATASET_CONFIG, PREPROCESSING_CONFIG, EVALUATION_CONFIG


PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_SIZE = 0.70
VALIDATION_SPLIT = 0.2


def _contains_class_images(directory: Path) -> bool:
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    return any(
        class_dir.is_dir() and any(
            file_path.is_file() and file_path.suffix.lower() in image_extensions
            for file_path in class_dir.iterdir()
        )
        for class_dir in directory.iterdir()
    )


def print_banner():
    banner = """
╔════════════════════════════════════════════════════════════════════════════════╗
║                                                                                ║
║         FAIRER CLASSICAL IMAGE BASELINES - DEMO                                ║
║        PCA-Reduced Animal Image Classification Comparison                      ║
║                                                                                ║
║  Algorithms Compared:                                                         ║
║    • KNN                     (after PCA reduction)                             ║
║    • Softmax Regression      (linear multiclass baseline)                      ║
║    • Gaussian Naive Bayes    (after PCA reduction)                             ║
║                                                                                ║
╚════════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def step_1_prepare_data(dataset_path=None, use_sample_dataset=False,
                        n_classes=4, samples_per_class=50):
    print("\n" + "="*80)
    print("STEP 1: PREPARE DATA")
    print("="*80)

    if dataset_path is not None:
        resolved_path = str(Path(dataset_path).expanduser().resolve())
        print(f"\nUsing custom dataset: {resolved_path}")
        return resolved_path

    if not use_sample_dataset and DATA_DIR.exists() and _contains_class_images(DATA_DIR):
        print(f"\nUsing existing real dataset: {DATA_DIR}")
        print("Sample demo dataset will not be generated")
        return str(DATA_DIR)

    print("\nCreating sample dataset...")
    dataset_path = create_sample_dataset(
        output_dir=str(DATA_DIR / "animal_dataset"),
        n_classes=n_classes,
        samples_per_class=samples_per_class
    )

    print(f"Dataset created: {dataset_path}")
    print(f"Classes: {n_classes}")
    print(f"Samples per class: {samples_per_class}")

    return dataset_path


def step_2_load_and_preprocess(dataset_path, image_size=None, random_seed=RANDOM_SEED):
    print("\n" + "="*80)
    print("STEP 2: LOAD & PREPROCESS IMAGES")
    print("="*80)

    if image_size is None:
        image_size = DATASET_CONFIG['image_size']
    
    processor = ImageProcessor(image_size=image_size, random_seed=random_seed)
    
    print(f"\nLoading images from: {dataset_path}")
    images, labels, label_mapping = processor.load_images_from_directory(dataset_path)
    
    print(f"\nLoaded {len(images)} images")
    print(f"Shape: {images.shape}")
    print(f"Classes: {list(label_mapping.values())}")
    
    print(f"\nPreprocessing...")
    X_processed = processor.preprocess_pipeline(images.copy(), normalize=True, flatten=True)
    
    print(f"\nPreprocessing complete")
    print(f"Original shape: {images.shape}")
    print(f"Processed shape: {X_processed.shape}")
    
    print(f"\nSplitting data (70% train, 20% val, 10% test)...")
    split_data = processor.split_dataset(
        X_processed, labels,
        train_size=TRAIN_SIZE,
        validation_split=VALIDATION_SPLIT
    )
    
    X_train_std, X_test_std, scaler = processor.standardize_features(
        split_data['X_train'], 
        split_data['X_test']
    )
    X_val_std = scaler.transform(split_data['X_val'])

    pca_components = PREPROCESSING_CONFIG.get('pca_components')
    if pca_components:
        X_train_final, X_test_final, reducer = processor.reduce_dimensionality(
            X_train_std,
            X_test_std,
            n_components=pca_components
        )
        X_val_final = reducer.transform(X_val_std)
    else:
        X_train_final = X_train_std
        X_test_final = X_test_std
        X_val_final = X_val_std
    
    print(f"\nData standardized")
    print(f"Train set: {X_train_final.shape}")
    print(f"Val set: {X_val_final.shape}")
    print(f"Test set: {X_test_final.shape}")
    
    return {
        'X_train': X_train_final,
        'X_val': X_val_final,
        'X_test': X_test_final,
        'y_train': split_data['y_train'],
        'y_val': split_data['y_val'],
        'y_test': split_data['y_test'],
        'label_mapping': label_mapping,
        'processor': processor,
        'X_processed': X_processed,
        'labels': labels,
        'image_size': image_size,
        'train_size': TRAIN_SIZE,
        'validation_split': VALIDATION_SPLIT,
        'pca_components': pca_components,
        'dataset_path': dataset_path
    }


def step_3_train_models(training_data, seeds=None):
    print("\n" + "="*80)
    print("STEP 3: TRAIN ALL MODELS")
    print("="*80)
    
    hyperparams = ALGORITHM_PARAMS
    seeds = seeds or [RANDOM_SEED]

    if len(seeds) == 1:
        pipeline = MLPipeline(random_seed=seeds[0])
        models = pipeline.create_models(hyperparams)

        print(f"\nModels created:")
        for name in models.keys():
            print(f"   • {name}")

        print(f"\nTraining models...")
        results = pipeline.train_all_models(
            models=models,
            X_train=training_data['X_train'],
            y_train=training_data['y_train'],
            X_test=training_data['X_test'],
            y_test=training_data['y_test'],
            X_val=training_data['X_val'],
            y_val=training_data['y_val']
        )

        return {
            'mode': 'single_seed',
            'pipeline': pipeline,
            'results': results,
            'stability': None,
            'seeds': seeds
        }

    print(f"\nRunning multi-seed evaluation with seeds: {seeds}")
    seed_experiment = SeedExperiment(seeds=seeds)
    seed_experiment.run_experiments(
        hyperparams=hyperparams,
        X=training_data['X_processed'],
        y=training_data['labels'],
        data_split_info={
            'train_size': training_data['train_size'],
            'validation_split': training_data['validation_split'],
            'image_size': training_data['image_size'],
            'pca_components': training_data['pca_components']
        }
    )
    stability = seed_experiment.analyze_stability()
    averaged_results = seed_experiment.get_average_results()

    return {
        'mode': 'multi_seed',
        'pipeline': None,
        'results': averaged_results,
        'stability': stability,
        'seeds': seeds
    }


def step_4_analyze_results(experiment_output):
    print("\n" + "="*80)
    print("STEP 4: ANALYZE RESULTS")
    print("="*80)

    results = experiment_output['results']
    multi_seed = experiment_output['mode'] == 'multi_seed'
    
    print("\nDETAILED COMPARISON:")
    print("-" * 80)
    
    for result in results:
        print(f"\n{result.model_name}:")
        if multi_seed:
            print(f"  Accuracy:   {result.metrics['accuracy']:.4f} ± {result.metrics.get('accuracy_std', 0.0):.4f}")
            print(f"  Precision:  {result.metrics['precision_weighted']:.4f} ± {result.metrics.get('precision_weighted_std', 0.0):.4f}")
            print(f"  Recall:     {result.metrics['recall_weighted']:.4f} ± {result.metrics.get('recall_weighted_std', 0.0):.4f}")
            print(f"  F1-Score:   {result.metrics['f1_weighted']:.4f} ± {result.metrics.get('f1_weighted_std', 0.0):.4f}")
            print(f"  Train time: {result.train_time:.6f}s ± {result.metrics.get('train_time_std', 0.0):.6f}s")
            print(f"  Test time:  {result.test_time:.6f}s ± {result.metrics.get('test_time_std', 0.0):.6f}s")
        else:
            print(f"  Accuracy:   {result.metrics['accuracy']:.4f}")
            print(f"  Precision:  {result.metrics['precision_weighted']:.4f}")
            print(f"  Recall:     {result.metrics['recall_weighted']:.4f}")
            print(f"  F1-Score:   {result.metrics['f1_weighted']:.4f}")
            print(f"  Train time: {result.train_time:.6f}s")
            print(f"  Test time:  {result.test_time:.6f}s")
    
    print("\nBEST MODELS:")
    print("-" * 80)
    
    best_acc = max(results, key=lambda x: x.metrics['accuracy'])
    best_f1 = max(results, key=lambda x: x.metrics['f1_weighted'])
    best_time = min(results, key=lambda x: x.train_time)
    
    print(f"✓ Best Accuracy: {best_acc.model_name} ({best_acc.metrics['accuracy']:.4f})")
    print(f"✓ Best F1-Score: {best_f1.model_name} ({best_f1.metrics['f1_weighted']:.4f})")
    print(f"✓ Fastest:       {best_time.model_name} ({best_time.train_time:.6f}s)")

    if multi_seed:
        print(f"✓ Averaged over seeds: {experiment_output['seeds']}")


def step_5_visualize_results(results, output_dir='results/plots', seeds=None, multi_seed=False):
    print("\n" + "="*80)
    print("STEP 5: VISUALIZE RESULTS")
    print("="*80)
    
    results_dict = {}
    for result in results:
        results_dict[result.model_name] = result.metrics
    
    visualizer = ResultVisualizer(
        results_dict,
        figsize=(16, 12),
        seeds=seeds,
        multi_seed=multi_seed
    )
    
    print(f"\nCreating visualizations...")
    
    visualizer.save_all_plots(output_dir=output_dir)
    
    print(f"\nVisualizations saved to: {output_dir}/")
    print(f"01_accuracy_comparison.png")
    print(f"02_metrics_heatmap.png")
    if not multi_seed:
        print(f"03_confusion_matrices.png")
    print(f"04_training_time.png")
    print(f"05_f1_score.png")
    print(f"06_summary_dashboard.png")


def step_6_demo_presentation():
    print("\n" + "="*80)
    print("STEP 6: PROJECT PRESENTATION")
    print("="*80)
    
    DemoPresenter.print_project_header()
    DemoPresenter.print_recommendations()


def main():
    parser = argparse.ArgumentParser(description='Demo script for ML Classification Project')
    parser.add_argument('--dataset', type=str, help='Path to dataset root directory')
    parser.add_argument('--quick', action='store_true', help='Quick demo (less data)')
    parser.add_argument('--sample-dataset', action='store_true', help='Force create a sample dataset for demo')
    parser.add_argument('--seeds', nargs='+', type=int, default=EVALUATION_CONFIG['default_seeds'],
                        help='One or more random seeds. Multiple seeds will report mean ± std and averaged plots')
    parser.add_argument('--full', action='store_true', default=True, help='Full demo (default)')
    
    args = parser.parse_args()
    
    print_banner()
    
    if args.quick:
        print("Running QUICK DEMO (reduced dataset)")
        n_classes = 3
        samples_per_class = 20
    else:
        print("Running FULL DEMO")
        n_classes = 4
        samples_per_class = 50

    if not args.sample_dataset:
        print("Default mode uses the existing real dataset when available")
    print(f"Image size: {DATASET_CONFIG['image_size']} | PCA components: {PREPROCESSING_CONFIG.get('pca_components')}")
    
    try:
        dataset_path = step_1_prepare_data(
            dataset_path=args.dataset,
            use_sample_dataset=args.sample_dataset,
            n_classes=n_classes,
            samples_per_class=samples_per_class
        )
        training_data = step_2_load_and_preprocess(dataset_path, random_seed=args.seeds[0])
        experiment_output = step_3_train_models(training_data, seeds=args.seeds)
        step_4_analyze_results(experiment_output)
        step_5_visualize_results(
            experiment_output['results'],
            seeds=experiment_output['seeds'],
            multi_seed=experiment_output['mode'] == 'multi_seed'
        )
        step_6_demo_presentation()
        
        print("\n" + "="*80)
        print("DEMO COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nOutput Location:")
        print("Results: /results/plots/")
        print("Recommendations: Check 06_summary_dashboard.png")
        print("\nDocumentation:")
        print("HYPERPARAMETER_GUIDE.md")
        print("README_PARAMS.md")
        print("config.py")
        print("main_analysis.ipynb")
        print("\nReady for presentation!\n")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
