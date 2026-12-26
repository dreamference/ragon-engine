RUN KIT: ACCEPT aabe025764728b456737e1dcb06942426d099ce94955097ce7a5dccbf4c997a8

| Point | Unchanged case | Kit 2 (red) | Kit 3 (green) |
| --- | --- | --- | --- |
| #3916 HOLDS | `test_other_hold_already_ended` | Started the work unit after the peer hold exited | Started zero units |
| #3929 HOLDS | `test_automatic_recovery_window` | Requested 1,020 seconds with 30 left | Requested 30 seconds |
| #3933 HOLDS | `test_unreadable_process_inventory` | Failed process inventory returned idle, exit 0 | Refused admission, exit 1 |
| #3931 HOLDS | `test_other_night` | Counted 16 hard pairs from the previous night | Counted zero hard and zero easy pairs |
| #4116 HOLDS | `test_wipe_after_failed_recovery` | Removed the recovery folder, exit 0 | Kept the folder when server facts could not be read, exit 1 |

All 61 manifest entries matched for kit 2 (`cad6e9170d06629d64b8bda6a0e38dcd6385adb497452208bdd815e6de7e7566`). All 63 matched for kit 3. The two original test files matched across both copies (`test_boundaries.py` SHA-256 prefix `461777a2`, `test_review.py` prefix `c19d90eb`). Each kit used its corresponding fixture helper. The replay used Python on arm64 with stand-ins and outbound SSH disabled inside the tests.

Two isolated reversals reproduced the original assertion failures. Removing the pre-start hold checks in `run.py` launched one work unit. Replacing `prod.sh asfound` with the health check in `wipe.sh` removed the recovery folder.

Both defaults are accepted. Bare `run.py --back` retains the night's absolute cutoff even if acquiring the lock takes time. Only an explicit UTC time grants a new cutoff. For a server found running, sessions and batch may increase with launcher sizing. Either value falling below its original value fails restoration proof. Image, executable, other recorded configuration, and guard state must still match, and both HTTP probes must return 200. A server found off must be verified off.

This verdict covers the five kit repairs. Output quality and speed on the real pair are measurements for the booked run.
