"""results/ lives on a shared /data disk that is sometimes full: retry small result writes on ENOSPC."""
import time


def retry(fn, tries=60, wait=30):
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if e.errno != 28 or i == tries - 1:
                raise
            print("disk full, retrying in", wait, "s", flush=True)
            time.sleep(wait)
