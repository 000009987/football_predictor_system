"""
Football Predictor - Daily Scheduler
======================================
Automates daily pipeline execution using APScheduler or cron.

Usage:
  # Run scheduler (keeps running, triggers daily at 7:00 AM)
  python schedulers/daily_scheduler.py

  # Or add to crontab:
  # 0 7 * * * cd /path/to/football_predictor && python pipeline.py --predict-today --no-update

  # Or use system cron via crontab -e:
  # 0 6 * * * /usr/bin/python3 /path/to/football_predictor/pipeline.py --update-data
  # 30 6 * * * /usr/bin/python3 /path/to/football_predictor/pipeline.py --predict-today --no-update
"""

import os
import sys
import logging
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

log = logging.getLogger(__name__)

def run_daily_job():
    """Execute the full daily prediction pipeline."""
    log.info("Scheduler triggered at %s", datetime.now().isoformat())
    
    try:
        from pipeline import DailyPipeline, format_report
        from data.fetcher import init_database
        
        init_database()
        pipeline = DailyPipeline()
        report = pipeline.run(update_data=True)
        
        print(format_report(report))
        log.info("Daily job completed successfully. %d value bets found.",
                 report.get("summary", {}).get("total_value_bets", 0))
        
    except Exception as exc:
        log.error("Daily job failed: %s", exc, exc_info=True)


def run_with_apscheduler():
    """Run using APScheduler (if installed)."""
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
        from apscheduler.triggers.cron import CronTrigger
        
        scheduler = BlockingScheduler()
        
        # Update data at 6:00 AM daily
        scheduler.add_job(
            run_daily_job,
            trigger=CronTrigger(hour=7, minute=0),
            id="daily_predictions",
            name="Daily Football Predictions",
        )
        
        log.info("Scheduler started. Daily job runs at 07:00 AM.")
        log.info("Press Ctrl+C to stop.")
        scheduler.start()
        
    except ImportError:
        log.warning("APScheduler not installed. Run manually or use cron.")
        log.info("Install with: pip install apscheduler")
        run_daily_job()  # Run once immediately


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                       format="%(asctime)s [%(levelname)s] %(message)s")
    
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    args = parser.parse_args()
    
    if args.once:
        run_daily_job()
    else:
        run_with_apscheduler()
