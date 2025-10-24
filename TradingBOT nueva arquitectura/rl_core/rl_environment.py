# rl_core/rl_environment.py

import gymnasium as gym
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any
from collections import deque # <-- Importamos deque

class TradingEnv(gym.Env):
    """
    Un entorno de simulación de trading para Aprendizaje por Refuerzo (RL).
    Implementa una recompensa ajustada por riesgo (volatilidad).
    """
    
    def __init__(self, df: pd.DataFrame, config: Dict[str, Any]):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        
        self.df = df
        self.features_df = df.drop(columns=['open', 'high', 'low', 'close'])
        self.prices = df[['close', 'open']] 
        
        self.config = config['rl_params']
        self.initial_balance = self.config['balance_inicial']
        self.spread_cost = self.config['spread_cost_pips'] * 0.0001 
        self.max_steps = len(self.df) - 1
        
        # --- Para la Recompensa Robusta ---
        self.reward_window_size = self.config['reward_history_window']
        self.step_rewards_history = deque(maxlen=self.reward_window_size)
        
        # --- 1. Definir Espacio de Acciones ---
        self.action_space = gym.spaces.Discrete(3) # 0: Hold, 1: Buy, 2: Sell
        
        # --- 2. Definir Espacio de Observación (El "Estado") ---
        features_shape = len(self.features_df.columns)
        self.observation_shape = (features_shape + 1,) # +1 para la posición
        
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=self.observation_shape, 
            dtype=np.float32
        )
        
        # --- 3. Inicializar Estado del Entorno ---
        self.current_step = 0
        self.balance = self.initial_balance
        self.last_balance = self.initial_balance
        self.position = 0
        self.entry_price = 0.0

    def reset(self, seed=None, options=None):
        """Reinicia el entorno al estado inicial."""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.balance = self.initial_balance
        self.last_balance = self.initial_balance
        self.position = 0
        self.entry_price = 0.0
        
        # Limpiar historial de recompensas
        self.step_rewards_history.clear()
        
        state = self._get_state()
        info = self._get_info()
        
        return state, info

    def _get_state(self) -> np.ndarray:
        """Construye el vector de estado actual."""
        features = self.features_df.iloc[self.current_step].values
        state = np.append(features, self.position).astype(np.float32)
        return state

    def _get_info(self) -> Dict:
        """Devuelve información de diagnóstico."""
        return {
            "step": self.current_step,
            "balance": self.balance,
            "position": self.position,
            "entry_price": self.entry_price
        }

    def _calculate_robust_reward(self, step_pnl: float) -> float:
        """
        Calcula una recompensa ajustada por riesgo.
        Recompensa = PnL / (Volatilidad(PnL) + epsilon)
        Esto enseña al agente a preferir ganancias estables sobre ganancias volátiles.
        """
        self.step_rewards_history.append(step_pnl)
        
        # No podemos calcular la volatilidad si no tenemos suficientes datos
        if len(self.step_rewards_history) < self.reward_window_size:
            return step_pnl # Devolver PnL simple al principio

        # Calcular la desviación estándar (volatilidad) de las recompensas
        # Usamos un historial de PnL *por paso*, no de balance
        std_dev = np.std(self.step_rewards_history)
        
        # Añadimos epsilon (un número muy pequeño) para evitar la división por cero
        epsilon = 1e-6 
        
        # Recompensa ajustada: PnL dividido por su volatilidad
        risk_adjusted_reward = step_pnl / (std_dev + epsilon)
        
        return risk_adjusted_reward

    def step(self, action: int):
        """Ejecuta un paso en el entorno."""
        
        current_price_close = self.prices.iloc[self.current_step]['close']
        next_step = min(self.current_step + 1, self.max_steps)
        execution_price = self.prices.iloc[next_step]['open']
        
        terminated = self.current_step >= self.max_steps - 1
        step_pnl = 0.0
        
        # --- Lógica de Trading ---
        
        if action == 1: # === ACCIÓN: COMPRAR ===
            if self.position == 0: 
                self.position = 1
                self.entry_price = execution_price + self.spread_cost
            elif self.position == -1: 
                pnl = (self.entry_price - execution_price)
                step_pnl += pnl # Registra la ganancia/pérdida de la venta
                self.balance += pnl
                self.position = 1
                self.entry_price = execution_price + self.spread_cost
                
        elif action == 2: # === ACCIÓN: VENDER ===
            if self.position == 0: 
                self.position = -1
                self.entry_price = execution_price - self.spread_cost
            elif self.position == 1: 
                pnl = (execution_price - self.entry_price)
                step_pnl += pnl # Registra la ganancia/pérdida de la compra
                self.balance += pnl
                self.position = -1
                self.entry_price = execution_price - self.spread_cost

        # --- Calcular P/L flotante y Recompensa Robusta ---
        
        current_account_value = self.balance
        if self.position == 1: # Si está comprado
            current_account_value += (current_price_close - self.entry_price)
        elif self.position == -1: # Si está vendido
            current_account_value += (self.entry_price - current_price_close)
            
        # PnL de este paso (cambio en el valor total de la cuenta)
        pnl_this_step = current_account_value - self.last_balance
        step_pnl += pnl_this_step # Añadir PnL flotante al PnL realizado
        
        self.last_balance = current_account_value
        
        # --- ¡Aquí está la nueva recompensa robusta! ---
        reward = self._calculate_robust_reward(step_pnl)
        
        self.current_step += 1
        state = self._get_state()
        info = self._get_info()
        
        return state, reward, terminated, False, info