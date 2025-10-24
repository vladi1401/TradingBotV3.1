# pyrobot/broker.py

import pandas as pd
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta
import numpy as np
import math
from forex_python.converter import CurrencyRates
import holidays
from typing import List, Dict, Union
from currency_converter import CurrencyConverter
import time
import logging

from .utils import ensure_connection
from .exceptions import ConnectionError, OrderError

def sign(x):
    return int(math.copign(1, x))

class PyRobot:

    def __init__(self, client_id: int, client_mdp: str, trading_serveur: str, leverage: float):
        self.client_id = client_id
        self.client_mdp = client_mdp
        self.trading_serveur = trading_serveur
        self.leverage = leverage # ¡¡El apalancamiento ahora es relevante!!
        self.cr = CurrencyRates()
        self.cc = CurrencyConverter()
        self.logger = logging.getLogger(__name__)

    # --- Funciones de Conexión (Sin Cambios) ---

    def _connect(self):
        """Intenta inicializar y hacer login una vez."""
        if not mt5.initialize():
            raise ConnectionError(f"mt5.initialize() falló. Código: {mt5.last_error()}")
            
        if not mt5.login(self.client_id, self.client_mdp, self.trading_serveur):
            raise ConnectionError(f"mt5.login() falló. Código: {mt5.last_error()}. Revisa credenciales.")
        
        self.logger.info(f"Conexión MT5 establecida para login {self.client_id} en {self.trading_serveur}")

    def _connect_with_backoff(self, max_retries=5, initial_delay=5):
        """Intenta conectar con 'exponential backoff'."""
        delay = initial_delay
        for i in range(max_retries):
            try:
                self._connect()
                return  # Éxito
            except ConnectionError as e:
                self.logger.warning(f"Intento de conexión {i+1}/{max_retries} fallido: {e}")
                if i == max_retries - 1:
                    self.logger.error("Máximo de reintentos de conexión alcanzado. Abandonando.")
                    raise  # Lanza la última excepción
                self.logger.info(f"Reintentando en {delay} segundos...")
                time.sleep(delay)
                delay *= 2 # Exponential backoff

    def initial_connection(self):
        """Llamado una vez al inicio para un fallo rápido si las credenciales son incorrectas."""
        self._connect_with_backoff()

    def shutdown(self):
        """Cierra la conexión con MT5."""
        self.logger.info("Cerrando conexión con MT5.")
        mt5.shutdown()

    def is_connected(self) -> bool:
        """Verifica si la terminal está conectada."""
        return mt5.terminal_info() is not None

    # --- Funciones de Mercado y Cuenta (Sin Cambios) ---

    @property
    @ensure_connection
    def market_open(self) -> bool:
        current_time = datetime.now(timezone.utc)
        us_holidays = holidays.US()
        if current_time.date() not in us_holidays:
            weekday = current_time.weekday()
            hour = current_time.hour
            if weekday == 4 and hour >= 22: return False
            elif weekday == 5: return False
            elif weekday == 6 and hour < 22: return False
            else: return True
        else:
            return False

    @property
    @ensure_connection
    def liquidity_hours(self) -> bool:
        current_utc_hour = datetime.now(timezone.utc).hour
        return 3 <= current_utc_hour < 22

    @ensure_connection
    def get_portfolio_pos_time(self):
        portfolio = {}
        positions = mt5.positions_get()
        if positions is None:
            if mt5.last_error() != mt5.RES_S_OK:
                 self.logger.warning(f"Error al obtener posiciones: {mt5.last_error()}")
            return None
        
        current_time_utc = datetime.now(timezone.utc)
        for position in positions:
            position_time_utc = datetime.fromtimestamp(position.time, tz=timezone.utc)
            position_age = current_time_utc - position_time_utc
            portfolio[position.symbol] = {
                'PosType' : 1 if position.type == mt5.POSITION_TYPE_BUY else -1,
                'Time': position_age,
                'Ticket': position.ticket, # <-- Añadimos el ticket
                'Volume': position.volume   # <-- Añadimos el volumen
            }
        return portfolio
        
    @ensure_connection
    def leverage_to_volume(self, ticker):
        """Calcula el volumen/lote basado en el apalancamiento y el equity."""
        try:
            account_info = mt5.account_info()
            if account_info is None:
                self.logger.error(f"Error al obtener info de cuenta: {mt5.last_error()}")
                return 0.01

            account_currency = account_info.currency
            account_equity = account_info.equity
            
            # Obtener el valor del lote (Lot Size)
            symbol_info = mt5.symbol_info(ticker)
            if symbol_info is None:
                self.logger.error(f"Error al obtener info del símbolo {ticker}: {mt5.last_error()}")
                return 0.01
            
            contract_size = symbol_info.trade_contract_size
            currency_base = symbol_info.currency_base
            
            # Calcular el valor de 1 lote en la moneda de la cuenta
            if currency_base == account_currency:
                lot_value = contract_size
            else:
                # Convertir el valor del contrato a la moneda de la cuenta
                tick = mt5.symbol_info_tick(ticker)
                if tick is None:
                    self.logger.error(f"No se pudo obtener el tick para {ticker} para calcular el volumen.")
                    return 0.01
                
                # Asumimos que la cotización es (BASE/QUOTE)
                # Si la moneda base es la de la cuenta (ej. EUR en cuenta EURUSD), usamos el precio
                if currency_base == account_currency:
                    lot_value = contract_size * tick.ask
                # Si la moneda de cotización es la de la cuenta (ej. USD en cuenta EURUSD), es directo
                elif symbol_info.currency_profit == account_currency:
                    lot_value = contract_size
                # Caso complejo (ej. operar EURJPY desde una cuenta USD)
                else:
                    # Usaremos un método más simple con forex_python
                    try: lot_value = self.cr.convert(currency_base, account_currency, contract_size)
                    except: lot_value = self.cc.convert(contract_size, currency_base, account_currency)

            # ¡¡Esta es la fórmula de gestión de riesgo!!
            # (Equity * Apalancamiento) / Valor_del_Lote = Lotes a usar
            # El apalancamiento aquí es tu *riesgo deseado*, no el del broker.
            # ej. leverage=1.0 significa que 1 lote usará 1 * equity
            
            # Tu leverage=4.42 (de la config anterior) es muy alto.
            # Usemos un leverage más seguro, ej. 0.1 (10% del equity)
            # ¡DEBES AJUSTAR ESTO EN TU CONFIG.YAML!
            volume = (account_equity * self.leverage) / lot_value
            volume = round(volume, 2) # Redondear a 2 decimales
            
            # Asegurarse de que el volumen no sea cero y sea al menos 0.01
            return max(volume, 0.01)

        except Exception as e:
            self.logger.error(f"Error en leverage_to_volume para {ticker}: {e}", exc_info=True)
            return 0.01
            
    # --- ¡¡NUEVAS FUNCIONES DE TRADING!! ---

    @ensure_connection
    def open_market_order(self, ticker: str, order_type: int):
        """
        Abre una orden a mercado (BUY o SELL).
        order_type: mt5.ORDER_TYPE_BUY o mt5.ORDER_TYPE_SELL
        """
        self.logger.info(f"Intentando abrir orden {order_type} para {ticker}...")
        
        tick = mt5.symbol_info_tick(ticker)
        if tick is None:
            raise OrderError(f"No se pudo obtener el tick para {ticker}")
            
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
        volume = self.leverage_to_volume(ticker) # Calcula el lote
        
        order_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": ticker,
            "volume": volume,
            "type": order_type,
            "price": price,
            "deviation": 20, # Slippage permitido
            "magic": 123456,
            "comment": "RL Bot Order",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(order_request)
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            msg = f"Fallo al enviar orden para {ticker}: {result.retcode} - {result.comment}"
            self.logger.error(msg)
            raise OrderError(msg)
        
        self.logger.info(f"¡ORDEN EJECUTADA! {ticker} Vol: {volume} a {result.price}")
        return result

    @ensure_connection
    def close_position_by_ticker(self, ticker: str):
        """
Cierra la primera posición abierta que encuentra para un ticker dado.
        """
        self.logger.info(f"Intentando cerrar posición para {ticker}...")
        
        # Obtener info de la posición
        positions = self.get_portfolio_pos_time()
        if not positions or ticker not in positions:
            self.logger.warning(f"No se encontró ninguna posición abierta para cerrar en {ticker}.")
            return

        pos_info = positions[ticker]
        ticket = pos_info['Ticket']
        volume = pos_info['Volume']
        is_buy_position = (pos_info['PosType'] == 1)
        
        # Para cerrar una COMPRA (BUY), debemos VENDER (SELL)
        # Para cerrar una VENTA (SELL), debemos COMPRAR (BUY)
        order_type = mt5.ORDER_TYPE_SELL if is_buy_position else mt5.ORDER_TYPE_BUY
        
        tick = mt5.symbol_info_tick(ticker)
        if tick is None:
            raise OrderError(f"No se pudo obtener el tick para cerrar {ticker}")
            
        price = tick.bid if is_buy_position else tick.ask # Precio opuesto

        order_request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket, # ¡El ticket de la posición a cerrar!
            "symbol": ticker,
            "volume": volume,
            "type": order_type,
            "price": price,
            "deviation": 20,
            "magic": 123456,
            "comment": "RL Bot Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        
        result = mt5.order_send(order_request)
        
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            msg = f"Fallo al cerrar orden {ticket} para {ticker}: {result.retcode} - {result.comment}"
            self.logger.error(msg)
            raise OrderError(msg)
        
        self.logger.info(f"¡POSICIÓN CERRADA! {ticker} Ticket: {ticket} a {result.price}")
        return result