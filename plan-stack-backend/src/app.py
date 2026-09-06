# Main Flask application for Frameworks Backend

import sys
from pathlib import Path

from flask import Flask
from flask_cors import CORS

_project_root = str(Path(__file__).resolve().parent.parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from .plan_stack import create_blueprint
from .assistant import create_assistant_blueprint


def create_app(config=None):
    """Create and configure the Flask application"""
    app = Flask(__name__)
    
    # Enable CORS for frontend integration
    CORS(app)
    
    # Load configuration if provided
    if config:
        app.config.update(config)
    
    # Register blueprints
    # Plan Stack routes
    plan_stack_bp = create_blueprint()
    app.register_blueprint(plan_stack_bp)
    
    # Assistant routes (new - isolated)
    assistant_bp = create_assistant_blueprint()
    app.register_blueprint(assistant_bp)
    
    return app


if __name__ == '__main__':
    app = create_app()
    # Keep local shortcut consistent with run.py default.
    # Same posture as run.py: loopback, no debugger (see the note there).
    app.run(host='127.0.0.1', port=5002, debug=False)
