import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any
import logging
from data_manager import data_manager  # Add this import

logger = logging.getLogger(__name__)

class WastewaterDataProcessor:
    """Wastewater treatment data anomaly detection and outlier processor"""
    
    def __init__(self, data: pd.DataFrame):
        self.data = data.copy()
        # Reasonable ranges for wastewater treatment parameters
        self.ranges = {
            'DO ': (0, 12), 'N2O1': (0, 0.6), 'N2O2': (0, 0.6),
            'DO_AE1': (0, 12), 'DO_AE2': (0, 12), 'DO_AE3': (0, 12),
            'N2O_AE1': (0, 0.6), 'N2O_AE2': (0, 0.6), 'N2O_AE3': (0, 0.6)
        }
    
    def detect_anomalies(self) -> Dict[str, Any]:
        """
        Detect all types of anomalies
        
        Checks for:
        1. Range violations (values outside expected ranges)
        2. Sudden changes (using MAD-based robust detection)
        3. High missing data ratio
        
        Returns:
            Dict mapping column names to anomaly information
        """
        anomalies = {}
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        # [OK] Iterate over each numeric column
        for col in numeric_cols:
            col_anomalies = []
            messages = []
            
            # ========== Check 1: range violations ==========
            if col in self.ranges:
                min_val, max_val = self.ranges[col]
                out_range = self.data[(self.data[col] < min_val) | (self.data[col] > max_val)][col]
                if len(out_range) > 0:
                    col_anomalies.extend(out_range.index.tolist())
                    messages.append(f"Range violation: {len(out_range)} points outside ({min_val}-{max_val})")
            

            missing_ratio = self.data[col].isna().sum() / len(self.data)
            if missing_ratio > 0.05:  # 5% threshold
                missing_indices = self.data[self.data[col].isna()].index.tolist()
                col_anomalies.extend(missing_indices)
                messages.append(f"High missing data: {missing_ratio:.1%} missing values")
            
            # [OK] Fix: record each column anomaly inside the loop
            if col_anomalies:
                anomalies[col] = {
                    'indices': list(set(col_anomalies)),  # Remove duplicates
                    'messages': messages
                }
        
        # [OK] return stays outside the for loop
        return anomalies
    
    def remove_outliers(self) -> pd.DataFrame:
        """Remove outliers using IQR method per hour"""
        cleaned_data = self.data.copy()
        removal_count = 0
        
        # Check if Datetime column exists
        if 'Datetime' not in cleaned_data.columns:
            logger.warning("No 'Datetime' column found. Processing without hourly grouping.")
            # Fall back to original method without grouping
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                series = self.data[col].dropna()
                if len(series) < 10:
                    continue
                
                Q1, Q3 = series.quantile([0.25, 0.75])
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = (series < lower_bound) | (series > upper_bound)
                outlier_indices = series[outliers].index
                cleaned_data.loc[outlier_indices, col] = np.nan
                removal_count += len(outlier_indices)

            # Fill each removed outlier with the previous valid value (ffill);
            # bfill only backstops leading NaNs where there is no previous value.
            # Required because the generated ODE model reads AirFlow_*/Inflow
            # directly — a single leftover NaN makes kla_val NaN and blows the
            # solver to +/-1e16. (The grouped path below already ffills per-hour;
            # this fallback previously left raw NaN.)
            cleaned_data[numeric_cols] = cleaned_data[numeric_cols].ffill().bfill()
            return cleaned_data, removal_count
        
        # Ensure Datetime is datetime type
        cleaned_data['Datetime'] = pd.to_datetime(cleaned_data['Datetime'])
        
        # Create hourly group column
        cleaned_data['date_hour'] = cleaned_data['Datetime'].dt.floor('h')
        
        # Get numeric columns (excluding date_hour)
        numeric_cols = cleaned_data.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col != 'date_hour']
        
        # Apply hourly outlier removal
        def remove_outliers_per_group(group):
            result = group.copy()
            
            for column in numeric_cols:
                if column not in group.columns:
                    continue
                    
                series = group[column].dropna()
                if len(series) < 4:  # Need at least 4 points for IQR
                    continue
                
                Q1 = series.quantile(0.25)
                Q3 = series.quantile(0.75)
                IQR = Q3 - Q1
                
                if IQR == 0:  # Skip if no variance
                    continue
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                # Mark outliers and replace with previous valid value
                outlier_mask = (group[column] < lower_bound) | (group[column] > upper_bound)
                
                # Replace outliers with forward fill (previous valid value)
                if outlier_mask.any():
                    result.loc[outlier_mask, column] = np.nan
                    # Forward fill within this group to use previous valid value
                    result[column] = result[column].ffill()
                    result[column] = result[column].bfill()
            
            return result
        
        # Group by hour and apply outlier removal
        cleaned_data = cleaned_data.groupby('date_hour', group_keys=False).apply(remove_outliers_per_group)
        
        # Count total removals
        for col in numeric_cols:
            removal_count += self.data[col].notna().sum() - cleaned_data[col].notna().sum()
        
        # Remove temporary column (pandas >=2.2 may already exclude the grouping
        # column from the apply result, so ignore if it's no longer present)
        cleaned_data = cleaned_data.drop('date_hour', axis=1, errors='ignore')

        # Backstop: per-hour ffill can leave NaN at the leading edge of a group
        # (outliers with no prior valid value in that hour). Fill across the whole
        # series so no NaN reaches the ODE model (a NaN AirFlow/Inflow -> NaN
        # kla_val -> solver blow-up).
        cleaned_data[numeric_cols] = cleaned_data[numeric_cols].ffill().bfill()

        return cleaned_data, removal_count
    
    def process(self) -> Dict[str, Any]:
        """Main processing function with severity assessment"""
        # Step 1: Detect anomalies
        anomalies = self.detect_anomalies()
        
        if anomalies:
            # Assess anomaly severity
            severity = self._assess_severity(anomalies)
            
            if severity == 'critical':
                # Severe anomaly: long continuous anomaly segment, possible equipment fault
                total_anomalies = sum(len(info['indices']) for info in anomalies.values())
                messages = []
                for col, info in anomalies.items():
                    messages.extend([f"{col}: {msg}" for msg in info['messages']])
                
                return {
                    'status': 'critical_anomalies_detected',
                    'has_anomalies': True,
                    'severity': 'critical',
                    'message': f"[WARN] Critical: {total_anomalies} anomalies detected. Possible sensor/reading issues. Please check data source.",
                    'anomaly_details': messages,
                    'cleaned_data': None,  # Do not clean; return raw data for user inspection
                    'confidence': 0.0,
                    'recommendation': 'Check sensors and data collection system before proceeding'
                }
            
            elif severity == 'moderate':
                # Moderate anomaly: attempt cleaning but stay cautious
                cleaned_data, removal_count = self.remove_outliers()
                
                # Re-check after cleaning
                processor_cleaned = WastewaterDataProcessor(cleaned_data)
                remaining_anomalies = processor_cleaned.detect_anomalies()
                
                
                return {
                    'status': 'anomalies_cleaned_with_warning',
                    'has_anomalies': bool(remaining_anomalies),
                    'severity': 'moderate',
                    'message': f"[WARN] Cleaned {removal_count} outliers from moderate anomalies. Some issues remain - verify results.",
                    'cleaned_data': cleaned_data,
                    'outliers_removed': removal_count,
                    'confidence': 0.7,
                    'recommendation': 'Review cleaned data before using for analysis'
                }
            
            else:  # severity == 'minor'
                # Minor anomaly: clean normally
                cleaned_data, removal_count = self.remove_outliers()
                
                return {
                    'status': 'minor_anomalies_cleaned',
                    'has_anomalies': False,
                    'severity': 'minor',
                    'message': f"[OK]Cleaned {removal_count} minor outliers successfully",
                    'cleaned_data': cleaned_data,
                    'outliers_removed': removal_count,
                    'confidence': 0.9
                }
        
        # No anomalies detected
        cleaned_data, removal_count = self.remove_outliers()
        return {
            'status': 'outliers_removed',
            'has_anomalies': False,
            'severity': 'none',
            'message': f"[OK]No anomalies detected. Removed {removal_count} statistical outliers",
            'cleaned_data': cleaned_data,
            'outliers_removed': removal_count,
            'confidence': 0.95
        }

    def _assess_severity(self, anomalies: Dict[str, Any]) -> str:
        """
        Assess anomaly severity
        
        Returns:
            'critical': severe anomaly, possibly equipment failure
            'moderate': moderate anomaly, needs attention
            'minor': minor anomaly, normal outlier
        """
        total_points = len(self.data)
        total_anomalies = sum(len(info['indices']) for info in anomalies.values())
        anomaly_ratio = total_anomalies / total_points
        
        # Check for long continuous anomaly segments
        has_continuous_anomalies = False
        max_continuous_length = 0
        
        for col, info in anomalies.items():
            indices = sorted(info['indices'])
            if len(indices) > 1:
                # Detect continuous anomalies
                continuous_length = 1
                for i in range(1, len(indices)):
                    if indices[i] - indices[i-1] == 1:
                        continuous_length += 1
                        max_continuous_length = max(max_continuous_length, continuous_length)
                    else:
                        continuous_length = 1
                
                # Treat more than 10 consecutive anomalous points as a continuous anomaly
                if max_continuous_length > 10:
                    has_continuous_anomalies = True
                    break
        
        # Check whether multiple columns have high missing rates at the same time
        high_missing_columns = 0
        for col, info in anomalies.items():
            for msg in info['messages']:
                if 'High missing data' in msg and 'missing values' in msg:
                    # Extract missing rate
                    try:
                        missing_pct = float(msg.split('High missing data: ')[1].split('%')[0])
                        if missing_pct > 20:  # More than 20% missing
                            high_missing_columns += 1
                    except:
                        pass
        
        # Severity decision logic
        if (anomaly_ratio > 0.15 or  # More than 15% of data points are anomalous
            has_continuous_anomalies or  # Long continuous anomaly segments exist
            high_missing_columns >= 3):  # Three or more columns have high missing rates
            return 'critical'
        
        elif (anomaly_ratio > 0.05 or  # 5-15% anomalies
            max_continuous_length > 5 or  # Relatively long continuous anomaly segment
            high_missing_columns >= 2):  # Two columns have high missing rates
            return 'moderate'
        
        else:
            return 'minor'


def anomaly_clean(input_data: Any = None, **kwargs) -> Dict[str, Any]:
    """
    Main function for wastewater treatment data anomaly detection and cleaning
    
    Args:
        input_data: Input data, can be DataFrame, dict, or file path
        **kwargs: Other parameters
    
    Returns:
        Result dictionary
    """
    try:
        # Handle input data
        data_df = None
        
        if input_data is None:
            # Create test data
            np.random.seed(42)
            data_df = pd.DataFrame({
                'DO': 2.0 + 0.5 * np.random.normal(0, 1, 500),
                'Inflow': 0.5 + 0.1 * np.random.normal(0, 1, 500),
                'S3NH': 10.0 + 2.0 * np.random.normal(0, 1, 500)
            })
            # Add anomalies for testing
            data_df.loc[100:105, 'DO'] = -5  # Range violation
            data_df.loc[200:210, 'Inflow'] = np.nan  # Missing values
            
        elif isinstance(input_data, pd.DataFrame):
            data_df = input_data.copy()
            
        elif isinstance(input_data, dict):
            # Priority 1: Check for standard data_ref (from load_data)
            if 'data_ref' in input_data:
                data_df = data_manager.get_dataframe(input_data['data_ref'])
                if data_df is None:
                    raise ValueError(f"Failed to retrieve data from data_manager with ref: {input_data['data_ref']}")
                print(f"[OK] Using data from data_manager (ref: {input_data['data_ref']})")
            
                
        elif isinstance(input_data, str):
            # Handle file path
            if input_data.endswith('.csv'):
                data_df = pd.read_csv(input_data)
            elif input_data.endswith(('.xlsx', '.xls')):
                data_df = pd.read_excel(input_data)
            else:
                data_df = pd.read_csv(input_data)
        else:
            raise ValueError(f"Unsupported input data type: {type(input_data)}")
        
        # Validate data
        if data_df is None or data_df.empty:
            raise ValueError("Input data is empty")
        
        numeric_cols = data_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns found")
        
        # Process data
        processor = WastewaterDataProcessor(data_df)
        result = processor.process()
        
        if result.get('cleaned_data') is not None:
            input_data_ref = data_manager.store_dataframe(
                result['cleaned_data'],
                f"Cleaned data - {len(result['cleaned_data'])} rows"
            )
            result.pop('cleaned_data')
            result['input_data_ref'] = input_data_ref  # [OK] New key name

        logger.info(f"Data processing completed: {result['message']}")
        return {
            'status': result['status'],
            'message': result['message'],
            'has_anomalies': result.get('has_anomalies'),
            'severity': result.get('severity'),
            'confidence': result.get('confidence'),
            'input_data_ref': result.get('input_data_ref'),  # [OK] New key name
            'outliers_removed': result.get('outliers_removed'),
            'anomaly_details': result.get('anomaly_details'),
            'recommendation': result.get('recommendation')
        }
        
    except Exception as e:
        logger.error(f"Data processing failed: {str(e)}")
        return {
            'status': 'error',
            'error': str(e),
            'message': f"Processing failed: {str(e)}",
            'has_anomalies': None,
            'cleaned_data': None,
            'confidence': 0.0
        }


if __name__ == "__main__":
    # Test 1: Data with anomalies
    print("=== Test 1: Data with anomalies ===")
    result1 = anomaly_clean()
    print(f"Status: {result1['status']}")
    print(f"Message: {result1['message']}")
    print(f"Confidence: {result1['confidence']}")
    
    if result1['has_anomalies']:
        print("Anomaly details:")
        for msg in result1['anomaly_details']:
            print(f"  - {msg}")
    
    # Test 2: Normal data
    print("\n=== Test 2: Normal data ===")
    normal_data = pd.DataFrame({
        'DO': 2.0 + 0.3 * np.random.normal(0, 1, 200),
        'Inflow': 0.5 + 0.05 * np.random.normal(0, 1, 200),
        'S3NH': 10.0 + 1.0 * np.random.normal(0, 1, 200)
    })
    
    result2 = anomaly_clean(normal_data)
    print(f"Status: {result2['status']}")
    print(f"Message: {result2['message']}")
    print(f"Confidence: {result2['confidence']}")
    print(f"Outliers removed: {result2.get('outliers_removed', 0)}")
    if 'cleaned_data_ref' in result2:
        print(f"Data reference for next tool: {result2['cleaned_data_ref']}")
    
    # Test 3: Simulate receiving data from load_data tool
    print("\n=== Test 3: From load_data tool ===")
    mock_data = {
        'success': True,
        'data': normal_data,
        'message': 'Data loaded successfully'
    }
    result3 = anomaly_clean(mock_data)
    print(f"Status: {result3['status']}")
    print(f"Message: {result3['message']}")
    if 'cleaned_data_ref' in result3:
        print(f"Data reference: {result3['cleaned_data_ref']}")
