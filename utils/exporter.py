import pandas as pd
from fpdf import FPDF
import logging
import os

class Exporter:
    def __init__(self, config):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.reports_dir = self.config['paths']['reports']
        if not os.path.exists(self.reports_dir):
            os.makedirs(self.reports_dir)

    def export_to_excel(self, trades_history, filename="backtest_report.xlsx"):
        """Exports trade history to an Excel file."""
        filepath = os.path.join(self.reports_dir, filename)
        try:
            trades_history.to_excel(filepath, index=False)
            self.logger.info(f"Excel report saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Error exporting to Excel: {e}")

    def export_to_pdf(self, metrics, filename="trading_report.pdf"):
        """Generates a summary report in PDF format."""
        filepath = os.path.join(self.reports_dir, filename)
        try:
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", 'B', 16)
            pdf.cell(200, 10, txt="Trading Strategy Analysis Report", ln=True, align='C')
            
            pdf.set_font("Arial", size=12)
            pdf.ln(10)
            pdf.cell(200, 10, txt=f"Symbol: {self.config['trading']['symbol']}", ln=True)
            pdf.cell(200, 10, txt=f"Initial Capital: {metrics['initial_balance']}", ln=True)
            pdf.cell(200, 10, txt=f"Final Balance: {metrics['final_balance']:.2f}", ln=True)
            pdf.cell(200, 10, txt=f"Total Profit: {metrics['total_profit']:.2f}", ln=True)
            pdf.cell(200, 10, txt=f"Win Rate: {metrics['win_rate']}", ln=True)
            pdf.cell(200, 10, txt=f"Total Trades: {metrics['total_trades']}", ln=True)
            
            # If visualizer plot exists, add it to PDF
            plot_path = os.path.join(self.reports_dir, "analysis_plot.png")
            if os.path.exists(plot_path):
                pdf.ln(10)
                pdf.image(plot_path, x=10, y=None, w=180)
                
            pdf.output(filepath)
            self.logger.info(f"PDF report saved to {filepath}")
        except Exception as e:
            self.logger.error(f"Error exporting to PDF: {e}")
