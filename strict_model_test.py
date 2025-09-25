#!/usr/bin/env python
# Strict test to isolate model compilation vs post-processing issues

import os, sys
sys.path.append('utils/common')
import cv2
import numpy as np
import tachy_rt.core.functions as rt_core
from functions import *

# Try to import scipy for statistical tests
try:
    from scipy import stats as scipy_stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("Warning: scipy not available. Distribution analysis will be skipped.")

def create_comprehensive_test_inputs():
    """Create comprehensive test inputs to verify model parameter responsiveness"""
    inputs = {}
    
    # Use the correct input shape for sep_23_model_416x416x3_inv-f.tachyrt: 416x416x3
    height, width, channels = 416, 416, 3
    
    # Test 1: Pure zeros
    inputs['zeros'] = np.zeros((1, height, width, channels), dtype=np.float32)
    
    # Test 2: Pure ones (scaled to 255 for uint8)
    inputs['ones'] = np.ones((1, height, width, channels), dtype=np.float32) * 255.0
    
    # Test 3: Random noise (0-255)
    np.random.seed(42)  # For reproducibility
    inputs['noise'] = np.random.randint(0, 256, (1, height, width, channels)).astype(np.float32)
    
    # Test 4: Large random values
    inputs['large'] = np.random.randn(1, height, width, channels).astype(np.float32) * 10.0
    
    # Test 5: Gradient pattern
    gradient = np.zeros((height, width, channels), dtype=np.float32)
    for i in range(height):
        gradient[i, :, :] = min(i, 255)
    inputs['gradient'] = gradient.reshape(1, height, width, channels)
    
    # Test 6: Checkerboard pattern
    checker = np.zeros((height, width, channels), dtype=np.float32)
    for i in range(0, height, 52):
        for j in range(0, width, 52):
            if (i//52 + j//52) % 2 == 0:
                checker[i:i+52, j:j+52] = 255.0
    inputs['checker'] = checker.reshape(1, height, width, channels)
    
    # Test 7: Realistic image patterns (simulating objects)
    # Circle pattern
    circle = np.zeros((height, width, channels), dtype=np.float32)
    center = (height//2, width//2)  # (208, 208)
    radius = 100
    y, x = np.ogrid[:height, :width]
    mask = (x - center[1])**2 + (y - center[0])**2 <= radius**2
    circle[mask] = 200.0
    inputs['circle'] = circle.reshape(1, height, width, channels)
    
    # Rectangle pattern
    rect = np.zeros((height, width, channels), dtype=np.float32)
    rect[100:300, 150:350] = 180.0
    inputs['rectangle'] = rect.reshape(1, height, width, channels)
    
    # Test 8: Edge cases - very small values
    inputs['tiny'] = np.random.rand(1, height, width, channels).astype(np.float32) * 0.001
    
    # Test 9: Edge cases - very large values
    inputs['huge'] = np.random.rand(1, height, width, channels).astype(np.float32) * 1000.0
    
    # Test 10: Negative values
    inputs['negative'] = np.random.randn(1, height, width, channels).astype(np.float32) * 50.0
    
    # Test 11: Structured patterns - horizontal lines
    h_lines = np.zeros((height, width, channels), dtype=np.float32)
    for i in range(0, height, 20):
        h_lines[i:i+5, :] = 150.0
    inputs['h_lines'] = h_lines.reshape(1, height, width, channels)
    
    # Test 12: Structured patterns - vertical lines
    v_lines = np.zeros((height, width, channels), dtype=np.float32)
    for j in range(0, width, 20):
        v_lines[:, j:j+5] = 150.0
    inputs['v_lines'] = v_lines.reshape(1, height, width, channels)
    
    # Test 13: Diagonal pattern
    diagonal = np.zeros((height, width, channels), dtype=np.float32)
    for i in range(height):
        for j in range(width):
            if abs(i - j) < 10:
                diagonal[i, j] = 200.0
    inputs['diagonal'] = diagonal.reshape(1, height, width, channels)
    
    # Test 14: Multi-scale patterns
    multiscale = np.zeros((height, width, channels), dtype=np.float32)
    # Small squares
    for i in range(0, height, 50):
        for j in range(0, width, 50):
            multiscale[i:i+10, j:j+10] = 100.0
    # Medium squares
    for i in range(0, height, 100):
        for j in range(0, width, 100):
            multiscale[i:i+30, j:j+30] = 150.0
    inputs['multiscale'] = multiscale.reshape(1, height, width, channels)
    
    # Test 15: Texture-like pattern
    texture = np.zeros((height, width, channels), dtype=np.float32)
    for i in range(0, height, 4):
        for j in range(0, width, 4):
            if (i//4 + j//4) % 2 == 0:
                texture[i:i+2, j:j+2] = 120.0
            else:
                texture[i:i+2, j:j+2] = 80.0
    inputs['texture'] = texture.reshape(1, height, width, channels)
    
    return inputs

def analyze_model_responsiveness(results):
    """Comprehensive analysis of model responsiveness to detect fixed parameters"""
    
    print("\n" + "="*80)
    print("COMPREHENSIVE MODEL RESPONSIVENESS ANALYSIS")
    print("="*80)
    
    # Convert results to array for analysis
    names = list(results.keys())
    outputs = np.array([results[name] for name in names])
    
    # 1. Basic Statistics
    print("\n1. BASIC STATISTICS")
    print("-" * 40)
    print(f"Number of test cases: {len(names)}")
    print(f"Output shape: {outputs[0].shape}")
    print(f"Total output elements per case: {outputs[0].size}")
    
    # Calculate statistics for each output
    stats = {}
    for i, name in enumerate(names):
        output = outputs[i]
        stats[name] = {
            'mean': np.mean(output),
            'std': np.std(output),
            'min': np.min(output),
            'max': np.max(output),
            'range': np.max(output) - np.min(output),
            'var': np.var(output)
        }
    
    # Print statistics table
    print(f"\n{'Test Case':<12} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10} {'Range':<10} {'Var':<10}")
    print("-" * 80)
    for name in names:
        s = stats[name]
        print(f"{name:<12} {s['mean']:<10.4f} {s['std']:<10.4f} {s['min']:<10.4f} {s['max']:<10.4f} {s['range']:<10.4f} {s['var']:<10.4f}")
    
    # 2. Pairwise Analysis
    print("\n2. PAIRWISE DIFFERENCE ANALYSIS")
    print("-" * 40)
    
    pairwise_diffs = {}
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            name1, name2 = names[i], names[j]
            diff = np.abs(outputs[i] - outputs[j])
            pairwise_diffs[f"{name1}_vs_{name2}"] = {
                'mean_diff': np.mean(diff),
                'max_diff': np.max(diff),
                'std_diff': np.std(diff),
                'median_diff': np.median(diff),
                'pct_diff': np.mean(diff) / (np.mean(np.abs(outputs[i])) + np.mean(np.abs(outputs[j])) + 1e-8) * 100
            }
    
    # Sort by mean difference
    sorted_diffs = sorted(pairwise_diffs.items(), key=lambda x: x[1]['mean_diff'], reverse=True)
    
    print(f"\n{'Comparison':<25} {'Mean Diff':<12} {'Max Diff':<12} {'Std Diff':<12} {'Pct Diff':<12}")
    print("-" * 80)
    for comp, diff_stats in sorted_diffs[:10]:  # Top 10 most different
        print(f"{comp:<25} {diff_stats['mean_diff']:<12.6f} {diff_stats['max_diff']:<12.6f} {diff_stats['std_diff']:<12.6f} {diff_stats['pct_diff']:<12.2f}%")
    
    # 3. Variance Analysis
    print("\n3. VARIANCE ANALYSIS")
    print("-" * 40)
    
    # Overall variance across all outputs
    overall_variance = np.var(outputs)
    overall_std = np.std(outputs)
    
    # Variance within each output
    within_variances = [np.var(output) for output in outputs]
    between_variance = np.var([np.mean(output) for output in outputs])
    
    print(f"Overall variance across all outputs: {overall_variance:.8f}")
    print(f"Overall std across all outputs: {overall_std:.8f}")
    print(f"Between-output variance (means): {between_variance:.8f}")
    print(f"Average within-output variance: {np.mean(within_variances):.8f}")
    print(f"Variance ratio (between/within): {between_variance / (np.mean(within_variances) + 1e-8):.4f}")
    
    # 4. Correlation Analysis
    print("\n4. CORRELATION ANALYSIS")
    print("-" * 40)
    
    # Flatten outputs for correlation
    flattened_outputs = np.array([output.flatten() for output in outputs])
    correlation_matrix = np.corrcoef(flattened_outputs)
    
    # Find highest correlations (excluding diagonal)
    correlations = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            corr = correlation_matrix[i, j]
            correlations.append((names[i], names[j], corr))
    
    correlations.sort(key=lambda x: abs(x[2]), reverse=True)
    
    print("Top correlations:")
    for name1, name2, corr in correlations[:5]:
        print(f"  {name1} vs {name2}: {corr:.6f}")
    
    # 5. Distribution Analysis
    print("\n5. DISTRIBUTION ANALYSIS")
    print("-" * 40)
    
    # Check if outputs follow similar distributions
    distribution_tests = []
    if SCIPY_AVAILABLE:
        for i in range(len(names)):
            for j in range(i+1, len(names)):
                try:
                    # Kolmogorov-Smirnov test
                    ks_stat, ks_p = scipy_stats.ks_2samp(outputs[i].flatten(), outputs[j].flatten())
                    distribution_tests.append((names[i], names[j], ks_stat, ks_p))
                except:
                    pass
    else:
        print("Skipping distribution analysis (scipy not available)")
    
    if distribution_tests:
        distribution_tests.sort(key=lambda x: x[2], reverse=True)  # Sort by KS statistic
        
        print("Distribution similarity tests (Kolmogorov-Smirnov):")
        print(f"{'Comparison':<25} {'KS Stat':<12} {'P-value':<12} {'Similar':<10}")
        print("-" * 70)
        for name1, name2, ks_stat, p_val in distribution_tests[:5]:
            similar = "Yes" if p_val > 0.05 else "No"
            print(f"{name1} vs {name2:<15} {ks_stat:<12.6f} {p_val:<12.6f} {similar:<10}")
    else:
        print("No distribution tests available (scipy not available)")
    
    # 6. Sensitivity Analysis
    print("\n6. SENSITIVITY ANALYSIS")
    print("-" * 40)
    
    # Test sensitivity to input variations
    sensitivity_scores = {}
    
    # Compare similar inputs
    similar_pairs = [
        ('zeros', 'tiny'),
        ('ones', 'huge'),
        ('h_lines', 'v_lines'),
        ('circle', 'rectangle'),
        ('gradient', 'diagonal')
    ]
    
    for name1, name2 in similar_pairs:
        if name1 in names and name2 in names:
            diff = np.mean(np.abs(outputs[names.index(name1)] - outputs[names.index(name2)]))
            sensitivity_scores[f"{name1}_vs_{name2}"] = diff
    
    print("Sensitivity to similar inputs:")
    for pair, score in sensitivity_scores.items():
        print(f"  {pair}: {score:.6f}")
    
    # 7. Final Assessment
    print("\n7. FINAL ASSESSMENT")
    print("-" * 40)
    
    # Calculate key metrics
    max_pairwise_diff = max([diff_stats['mean_diff'] for diff_stats in pairwise_diffs.values()])
    min_pairwise_diff = min([diff_stats['mean_diff'] for diff_stats in pairwise_diffs.values()])
    avg_pairwise_diff = np.mean([diff_stats['mean_diff'] for diff_stats in pairwise_diffs.values()])
    
    # Calculate coefficient of variation
    output_means = [np.mean(output) for output in outputs]
    cv = np.std(output_means) / (np.mean(output_means) + 1e-8)
    
    print(f"Maximum pairwise difference: {max_pairwise_diff:.8f}")
    print(f"Minimum pairwise difference: {min_pairwise_diff:.8f}")
    print(f"Average pairwise difference: {avg_pairwise_diff:.8f}")
    print(f"Coefficient of variation: {cv:.6f}")
    print(f"Overall variance: {overall_variance:.8f}")
    
    # Assessment thresholds
    EXCELLENT_THRESHOLD = 1.0
    GOOD_THRESHOLD = 0.5
    POOR_THRESHOLD = 0.1
    FIXED_THRESHOLD = 0.001
    
    print(f"\nASSESSMENT:")
    if max_pairwise_diff > EXCELLENT_THRESHOLD:
        print("✅ EXCELLENT: Model parameters are highly responsive!")
        print("   Different inputs produce significantly different outputs.")
        print("   Model is working correctly - issue is likely in post-processing.")
    elif max_pairwise_diff > GOOD_THRESHOLD:
        print("✅ GOOD: Model parameters are responsive!")
        print("   Model responds well to different inputs.")
        print("   Issue may be in post-processing or threshold settings.")
    elif max_pairwise_diff > POOR_THRESHOLD:
        print("⚠️  POOR: Model parameters show limited responsiveness!")
        print("   Model responds weakly to different inputs.")
        print("   Could be model compilation issue or very conservative weights.")
    elif max_pairwise_diff > FIXED_THRESHOLD:
        print("❌ VERY POOR: Model parameters are nearly fixed!")
        print("   Model shows minimal response to different inputs.")
        print("   Likely model compilation or weight initialization issue.")
    else:
        print("❌ FIXED: Model parameters are completely fixed!")
        print("   All inputs produce identical outputs.")
        print("   Definite model compilation or conversion issue.")
    
    return {
        'max_pairwise_diff': max_pairwise_diff,
        'overall_variance': overall_variance,
        'cv': cv,
        'stats': stats,
        'pairwise_diffs': pairwise_diffs,
        'correlations': correlations
    }

def test_raw_model_output(model_path):
    """Test raw model output without any post-processing"""
    
    print("="*80)
    print("STRICT MODEL COMPILATION TEST")
    print("="*80)
    print("Testing RAW model output (no post-processing)")
    print("This will determine if the issue is in model compilation or post-processing")
    print("="*80)
    
    # Setup - Match ppe_example_started_org_modify.py exactly
    interface = os.environ.get("TACHY_INTERFACE", "spi:host")
    model_name = "BSNet0-20240820_0-YOLOv9"  # Use same name as the working script
    
    print(f"Environment TACHY_INTERFACE: {os.environ.get('TACHY_INTERFACE', 'NOT SET')}")
    print(f"Using interface: {interface}")
    
    # Skip firmware boot (matching working example which has boot() commented out)
    print("Skipping firmware boot (matching working example behavior)")
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    # Check file size
    file_size = os.path.getsize(model_path)
    print(f"Model file size: {file_size} bytes ({file_size/1024/1024:.2f} MB)")
    
    # Load model
    print(f"Loading model: {model_path}")
    print(f"Interface: {interface}")
    print(f"Model name: {model_name}")
    ret = rt_core.save_model(interface, model_name, rt_core.MODEL_STORAGE_MEMORY, model_path, overwrite=True)
    print(f"Model save result: {ret}")
    if not ret:
        error_code = rt_core.get_last_error_code()
        print(f"❌ Model loading failed! Error: {error_code}")
        print("Common error codes:")
        print("  601: Model file not found")
        print("  602: Model format incompatible")
        print("  603: Model size too large")
        print("  604: Memory allocation failed")
        print("  605: Hardware initialization failed")
        return False
    
    # Create instance - Use EXACT same config as ppe_example_started_org_modify.py
    config = {
        "global": {
            "name": model_name,
            "data_type": rt_core.DTYPE_FLOAT16,
            "buf_num": 5,
            "max_batch": 1,
            "npu_mask": -1
        },
        "input": [
            {
                "method": rt_core.INPUT_FMT_BINARY,
                "std": 255.0,
                "mean": 0.0
            }
        ],
        "output": {
            "reorder": True
        }
    }
    
    print(f"Creating instance with config: {config}")
    ret = rt_core.make_instance(interface, model_name, model_name, "frame_split", config)
    print(f"Make instance result: {ret}")
    if not ret:
        error_code = rt_core.get_last_error_code()
        print(f"❌ Instance creation failed! Error: {error_code}")
        print("Common error codes:")
        print("  602: Model not found or incompatible")
        print("  603: Configuration mismatch")
        print("  604: Memory allocation failed")
        print("  605: Hardware initialization failed")
        print("\nTrying to continue anyway (matching working example behavior)...")
        # Don't return False, continue like the working example does
    
    # Connect instance
    print("Connecting to instance...")
    ret, instance = rt_core.connect_instance(interface, model_name)
    if not ret:
        error_code = rt_core.get_last_error_code()
        print(f"❌ Instance connection failed! Error: {error_code}")
        print("This might be a timing issue. Trying again in 2 seconds...")
        import time
        time.sleep(2)
        ret, instance = rt_core.connect_instance(interface, model_name)
        if not ret:
            error_code = rt_core.get_last_error_code()
            print(f"❌ Second connection attempt failed! Error: {error_code}")
            return False
        else:
            print("✅ Second connection attempt successful!")
    else:
        print("✅ Instance connection successful!")
    
    # Test with comprehensive inputs
    test_inputs = create_comprehensive_test_inputs()
    results = {}
    
    print("\nTesting with extreme inputs:")
    print("-" * 60)
    
    for name, input_data in test_inputs.items():
        print(f"\nTesting: {name}")
        print(f"Input stats - min: {input_data.min():.4f}, max: {input_data.max():.4f}, mean: {input_data.mean():.4f}")
        
        # Run inference - match working example format: process([[image]])
        instance.process([[input_data]])
        ret = instance.get_result()
        
        # Get raw output
        raw_output = ret['buf'].view(np.float32)
        print(f"Raw output shape: {raw_output.shape}")
        print(f"Raw output min/max: {raw_output.min():.4f} / {raw_output.max():.4f}")
        print(f"Raw output mean: {raw_output.mean():.4f}")
        print(f"Raw output std: {raw_output.std():.4f}")
        
        # Store results
        results[name] = raw_output.copy()
    
    # Comprehensive analysis
    analysis_results = analyze_model_responsiveness(results)
    
    # Cleanup
    rt_core.deinit_instance(interface, model_name)
    
    return results

def test_post_processing_comprehensively(results):
    """Test post-processing comprehensively to isolate the issue"""
    
    print("\n" + "="*80)
    print("COMPREHENSIVE POST-PROCESSING TEST")
    print("="*80)
    
    # Load post-processing
    config_path = "/home/dpi/raspberrypi_20241016/inference/example/utils/object_detection_yolov9/req_files_ppr/post_process_416x416x3.json"
    post_module_dir = "/home/dpi/raspberrypi_20241016/inference/example/utils/object_detection_yolov9/req_files_ppr/"
    
    try:
        post_config = read_json(config_path)
        sys.path.append(post_module_dir)
        post_module = __import__('post_process')
        decoder = post_module.Decoder(post_config)
        
        print("Post-processing configuration:")
        print(f"  Object threshold: {post_config.get('OBJ_THRESHOLD', 'N/A')}")
        print(f"  NMS threshold: {post_config.get('NMS_THRESHOLD', 'N/A')}")
        print(f"  Pre threshold: {post_config.get('PRE_THRESHOLD', 'N/A')}")
        print(f"  Number of classes: {post_config.get('N_CLASSES', 'N/A')}")
        print(f"  Max objects: {post_config.get('N_MAX_OBJ', 'N/A')}")
        
        print("\nTesting post-processing with different raw outputs:")
        print("-" * 70)
        
        detection_results = {}
        
        for name, raw_output in results.items():
            try:
                # Test with standard reference box (416x416 dimensions)
                reference_box = np.array([[0, 0, 415, 415]], dtype=np.float32)
                anno = decoder.main(raw_output, reference_box)
                
                detection_results[name] = {
                    'num_detections': len(anno),
                    'detections': anno.copy() if len(anno) > 0 else [],
                    'raw_output_stats': {
                        'mean': np.mean(raw_output),
                        'std': np.std(raw_output),
                        'min': np.min(raw_output),
                        'max': np.max(raw_output)
                    }
                }
                
                print(f"{name:>12}: {len(anno):>3} detections")
                if len(anno) > 0:
                    # Show first few detections
                    for i, det in enumerate(anno[:3]):
                        conf = det[0] if len(det) > 0 else 0
                        cls = det[1] if len(det) > 1 else 0
                        bbox = det[2:6] if len(det) > 5 else [0,0,0,0]
                        print(f"             Det {i+1}: conf={conf:.4f}, cls={cls}, bbox={bbox}")
                else:
                    print("             No detections")
                    
            except Exception as e:
                print(f"{name:>12}: Post-processing error: {e}")
                detection_results[name] = {'error': str(e)}
        
        # Analyze detection patterns
        print("\n" + "="*80)
        print("DETECTION PATTERN ANALYSIS")
        print("="*80)
        
        # Count detections by input type
        detection_counts = {}
        for name, result in detection_results.items():
            if 'error' not in result:
                detection_counts[name] = result['num_detections']
        
        print("\nDetection counts by input type:")
        print("-" * 40)
        sorted_counts = sorted(detection_counts.items(), key=lambda x: x[1], reverse=True)
        for name, count in sorted_counts:
            print(f"{name:>15}: {count:>3} detections")
        
        # Analyze detection diversity
        print("\nDetection diversity analysis:")
        print("-" * 40)
        
        # Check if different inputs produce different detection patterns
        unique_detection_counts = len(set(detection_counts.values()))
        total_inputs = len(detection_counts)
        
        print(f"Unique detection counts: {unique_detection_counts} out of {total_inputs} inputs")
        print(f"Diversity ratio: {unique_detection_counts / total_inputs:.2f}")
        
        # Check for patterns in detection results
        high_detection_inputs = [name for name, count in detection_counts.items() if count > 5]
        low_detection_inputs = [name for name, count in detection_counts.items() if count <= 5]
        zero_detection_inputs = [name for name, count in detection_counts.items() if count == 0]
        
        print(f"\nHigh detection inputs (>5): {high_detection_inputs}")
        print(f"Low detection inputs (1-5): {low_detection_inputs}")
        print(f"Zero detection inputs: {zero_detection_inputs}")
        
        # Test with different threshold settings
        print("\n" + "="*80)
        print("THRESHOLD SENSITIVITY TEST")
        print("="*80)
        
        # Test with modified thresholds
        test_thresholds = [
            {'OBJ_THRESHOLD': 0.001, 'NMS_THRESHOLD': 0.001},
            {'OBJ_THRESHOLD': 0.01, 'NMS_THRESHOLD': 0.01},
            {'OBJ_THRESHOLD': 0.1, 'NMS_THRESHOLD': 0.1},
            {'OBJ_THRESHOLD': 0.5, 'NMS_THRESHOLD': 0.5}
        ]
        
        # Test with a representative input (noise)
        if 'noise' in results:
            test_output = results['noise']
            print(f"\nTesting threshold sensitivity with 'noise' input:")
            print("-" * 50)
            
            for thresh_config in test_thresholds:
                try:
                    # Create modified decoder
                    modified_config = post_config.copy()
                    modified_config.update(thresh_config)
                    modified_decoder = post_module.Decoder(modified_config)
                    
                    anno = modified_decoder.main(test_output, np.array([[0, 0, 415, 415]], dtype=np.float32))
                    print(f"Obj={thresh_config['OBJ_THRESHOLD']:.3f}, NMS={thresh_config['NMS_THRESHOLD']:.3f}: {len(anno)} detections")
                    
                except Exception as e:
                    print(f"Obj={thresh_config['OBJ_THRESHOLD']:.3f}, NMS={thresh_config['NMS_THRESHOLD']:.3f}: Error - {e}")
        
        # Final assessment
        print("\n" + "="*80)
        print("POST-PROCESSING ASSESSMENT")
        print("="*80)
        
        if unique_detection_counts > total_inputs * 0.5:
            print("✅ POST-PROCESSING IS WORKING!")
            print("   Different inputs produce different detection patterns.")
            print("   Post-processing is responsive to input variations.")
        elif unique_detection_counts > 1:
            print("⚠️  POST-PROCESSING SHOWS LIMITED RESPONSIVENESS!")
            print("   Some inputs produce different results, but limited diversity.")
            print("   May need threshold adjustment or configuration review.")
        else:
            print("❌ POST-PROCESSING IS NOT RESPONSIVE!")
            print("   All inputs produce identical detection results.")
            print("   Likely threshold or configuration issue.")
        
        return detection_results
        
    except Exception as e:
        print(f"Post-processing test failed: {e}")
        return None

if __name__ == "__main__":
    # Configuration
    model_path = "/home/dpi/raspberrypi_20241016/inference/example/utils/object_detection_yolov9/req_files_ppr/sep_23_model_416x416x3_inv-f.tachyrt"
    
    print("🚀 Starting Comprehensive Model Parameter Test")
    print("="*80)
    print("This test will determine if model parameters are fixed or responsive")
    print("by testing with 15 different input patterns and analyzing outputs.")
    print("="*80)
    
    # Run comprehensive model test
    results = test_raw_model_output(model_path)
    
    if results:
        # Test post-processing comprehensively
        detection_results = test_post_processing_comprehensively(results)
        
        # Final summary
        print("\n" + "="*80)
        print("FINAL SUMMARY")
        print("="*80)
        
        if detection_results:
            print("✅ Both model and post-processing tests completed successfully!")
            print("\nKey findings:")
            print("- Model responsiveness: Check the comprehensive analysis above")
            print("- Post-processing responsiveness: Check the detection pattern analysis above")
            print("- Recommendations: Review the assessment sections for next steps")
        else:
            print("⚠️  Model test completed, but post-processing test failed!")
            print("   This suggests the issue may be in post-processing configuration.")
    else:
        print("❌ Model test failed!")
        print("   Check the error messages above for troubleshooting.")
    
    print("\n" + "="*80)
    print("COMPREHENSIVE TEST COMPLETE")
    print("="*80)
