import argparse
from time import sleep

import psycopg
from psycopg.rows import dict_row

from app.safety.vision.state import REFRESH_SECONDS, update_board_states


def main() -> None:
    parser = argparse.ArgumentParser(description="Update server-side exam seat monitoring states.")
    parser.add_argument("--once", action="store_true", help="Run a single state update and exit.")
    args = parser.parse_args()
    with psycopg.connect(autocommit=True, row_factory=dict_row, connect_timeout=5) as db:
        try:
            while True:
                update_board_states(db)
                if args.once:
                    return
                sleep(REFRESH_SECONDS)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
