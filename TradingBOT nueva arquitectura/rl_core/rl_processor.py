# rl_core/rl_processor.py

import pandas as pd
import numpy as np
import talib as ta
import os
import glob # <-- Importado para buscar archivos
import logging
from typing import Dict, Any

class RLProcessor:
    """Carga y procesa datos CSV para el entorno de RL."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.features_config = config['features']
        self.logger = logging.getLogger(__name__)

    def get_training_data(self) -> pd.DataFrame:
        """Carga y procesa TODOS los CSV de entrenamiento de la carpeta csv_data."""
        
        csv_dir = os.path.join(os.path.dirname(__file__), '..', 'csv_data')
        csv_pattern = os.path.join(csv_dir, "*.csv") # Patrón para buscar todos los CSV
        csv_files = glob.glob(csv_pattern)
        
        if not csv_files:
            msg = f"No se encontraron archivos .csv en la carpeta: {csv_dir}"
            self.logger.critical(msg)
            raise FileNotFoundError(msg)
            
        self.logger.info(f"Cargando {len(csv_files)} archivos CSV desde {csv_dir}...")
        
        all_dataframes = []
        for file_path in csv_files:
            try:
                data = pd.read_csv(
                    file_path, delimiter=';', header=None,
                    names=['datetime_str', 'open', 'high', 'low', 'close', 'tick_volume'],
                    usecols=[0, 1, 2, 3, 4, 5]
                )
                data['time'] = pd.to_datetime(data['datetime_str'], format='%Y%m%d %H%M%S')
                data = data.set_index('time')
                data = data.drop(['datetime_str', 'tick_volume'], axis=1)
                all_dataframes.append(data)
            except Exception as e:
                self.logger.error(f"Error al procesar el archivo {file_path}: {e}")

        if not all_dataframes:
            msg = "No se pudo cargar ningún dataframe de los archivos CSV."
            self.logger.critical(msg)
            raise ValueError(msg)
            
        # Unir todos los dataframes y ordenarlos por fecha
        full_data = pd.concat(all_dataframes)
        full_data = full_data.sort_index()
        # Eliminar duplicados si los archivos se solapan
        full_data = full_data[~full_data.index.duplicated(keep='first')] 
        
        self.logger.info(f"Datos CSV unificados. Total de filas: {len(full_data)}")
        self.logger.info("Calculando características...")
        processed_data = self.calculate_features(full_data)
        
        # Limpiar NaNs (crucial para RL)
        processed_data = processed_data.replace([np.inf, -np.inf], np.nan)
        processed_data = processed_data.dropna()
        
        self.logger.info(f"Datos procesados. Filas listas para entrenar: {len(processed_data)}")
        return processed_data

            
    def calculate_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calcula todas las características (indicadores) para el estado de RL."""
        
        close = data['close']
        
        # EMA
        ema_window = self.features_config['ema_window']
        data['ema'] = ta.EMA(close, timeperiod=ema_window)
        data['ema_spread'] = data['close'] - data['ema']

        # RSI
        data['rsi'] = ta.RSI(close, timeperiod=self.features_config['rsi_window'])
        
        # ATR
        data['atr'] = ta.ATR(
            data['high'], data['low'], data['close'], 
            timeperiod=self.features_config['atr_window']
        )
        
        # Momentums
        for window in self.features_config['momentum_windows']:
            data[f'momentum_{window}'] = close.pct_change(window)
        
        # Normalizar indicadores (ayuda a la red neuronal)
        # Normalizamos solo las características, no O-H-L-C
        data['ema_spread'] = (data['ema_spread'] - data['ema_spread'].mean()) / data['ema_spread'].std()
        data['rsi'] = (data['rsi'] - 50) / 50 # Centrado en 0
        data['atr'] = (data['atr'] - data['atr'].mean()) / data['atr'].std()
        
        for window in self.features_config['momentum_windows']:
            col = f'momentum_{window}'
            data[col] = (data[col] - data[col].mean()) / data[col].std()

        # Devolvemos solo las columnas que usaremos
        feature_cols = ['open', 'high', 'low', 'close'] + \
                       [col for col in data.columns if col not in ['open', 'high', 'low', 'close', 'ema']]
                       
        return data[feature_cols]