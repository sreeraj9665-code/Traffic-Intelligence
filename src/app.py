import sys
import traceback
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt

from src.core.model_manager import ModelManager
from src.ui.windows.main_window import MainWindow
from src.ui.windows.setup_wizard import SetupWizard
from src.ui.windows.error_dialog import ErrorDialog
from src.utils.logger import app_logger

def run_app():
    """
    Main application launcher with commercial error handling interceptor
    and setup wizard.
    """
    app = QApplication(sys.argv)
    app.setApplicationName("TrafficVision AI")
    app.setStyle("Fusion")

    # Initialize Model Manager
    model_manager = ModelManager()

    # Commercial Unhandled Exception Hook
    def custom_exception_hook(exctype, value, tb):
        raw_trace = "".join(traceback.format_exception(exctype, value, tb))
        app_logger.error(f"Unhandled Exception Intercepted:\n{raw_trace}")

        problem = "Application Runtime Diagnostic Alert"
        reason = f"{exctype.__name__}: {str(value)}"
        suggested_fix = "Please verify inputs, check hardware acceleration settings, or save diagnostic log."

        dialog = ErrorDialog(problem, reason, suggested_fix, raw_trace=raw_trace)
        dialog.exec()

    sys.excepthook = custom_exception_hook

    # Launch Setup Wizard on First Run / Diagnostics
    wizard = SetupWizard(model_manager)
    if wizard.exec() == SetupWizard.DialogCode.Accepted:
        main_win = MainWindow()
        main_win.show()
        sys.exit(app.exec())

if __name__ == "__main__":
    run_app()
