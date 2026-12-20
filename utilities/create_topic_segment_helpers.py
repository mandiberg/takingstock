"""Create and populate SegmentHelper_T{id}_{token} tables, one per topic.

New tables are marked with a table comment and populated in committed image_id
ranges. Re-running resumes marked tables from their highest image_id. Unmarked
tables are skipped untouched, including tables created by older script versions
(unless --add-unique-to-existing is passed). Do not run multiple copies at once.
The source tables must not change during a run or between an interruption and
its resumption; earlier image IDs are not revisited.

Examples:
    python utilities/create_topic_segment_helpers.py --dry-run
    python utilities/create_topic_segment_helpers.py --topics 2,6,21
    python utilities/create_topic_segment_helpers.py --chunk-size 250000
"""
import argparse
import os
import sys
import time
from datetime import datetime

from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import NullPool

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(1, REPO_ROOT)

from mp_db_io import DataIO  # noqa: E402

TOPICS = {
    0: ["sport", "exercis", "activ", "athlet", "fit", "train", "workout", "lifestyl", "healthi", "yoga"],
    1: ["outsid", "think", "sceneri", "landscap", "calm", "contempl", "peac", "retir", "pension", "blur"],
    2: ["chef", "kitchen", "cook", "apron", "cut", "hard", "occup", "food", "restaur", "uniform"],
    3: ["mustach", "player", "competit", "number", "soccer", "classroom", "limb", "ginger", "count", "curios"],
    4: ["occup", "adolesc", "employ", "expertis", "wisdom", "squar", "world", "project", "intellig", "composit"],
    5: ["denim", "pant", "pocket", "convers", "secur", "sweatshirt", "danger", "timber", "knee", "pigtail"],
    6: ["citi", "urban", "travel", "journey", "street", "sole", "vacat", "walk", "outdoor", "trip"],
    7: ["light", "phenomenon", "pictur", "natur", "brick", "cheek", "glow", "neutral", "lamp", "illumin"],
    8: ["vintag", "retro", "banner", "classic", "poster", "even", "cotton", "logo", "candi", "gown"],
    9: ["makeup", "fashion", "glamour", "beauti", "model", "eleg", "hair", "hairstyl", "style", "sensual"],
    10: ["drink", "reclin", "alcohol", "refresh", "bottl", "unusu", "chocol", "wine", "bunni", "rabbit"],
    11: ["busi", "corpor", "execut", "success", "manag", "offic", "suit", "profession", "confid", "work"],
    12: ["shoe", "attitud", "determin", "pride", "individu", "desir", "cross", "challeng", "club", "length"],
    13: ["shadow", "multiraci", "magic", "plastic", "surgeri", "develop", "silhouett", "author", "tech", "attack"],
    14: ["stop", "skateboard", "ecolog", "skate", "exot", "extrem", "illustr", "poverti", "forbid", "friday"],
    15: ["muscl", "romant", "shape", "valentin", "heart", "muscular", "lift", "chest", "athlet", "bicep"],
    16: ["food", "eat", "diet", "fruit", "fresh", "healthi", "meal", "breakfast", "kitchen", "sweet"],
    17: ["garden", "plant", "farm", "rural", "growth", "agricultur", "nose", "farmer", "harvest", "natur"],
    18: ["board", "tone", "negat", "headach", "solut", "ribbon", "ecstat", "decis", "choic", "hindu"],
    19: ["masculin", "conscious", "macho", "eyebrow", "ladi", "eyelash", "perspect", "temptat", "deadlin", "old-fashion"],
    20: ["medic", "doctor", "colleg", "hospit", "stethoscop", "health", "healthcar", "medicin", "clinic", "nurs"],
    21: ["educ", "studi", "book", "student", "elementari", "univers", "schoolgirl", "learn", "read", "childhood"],
    22: ["finger", "gestur", "point", "thumb", "show", "symbol", "hand", "sign", "emot", "express"],
    23: ["depress", "stress", "problem", "mood", "frustrat", "sad", "worri", "tire", "heel", "balloon"],
    24: ["winter", "autumn", "cold", "fall", "warm", "scarf", "season", "snow", "forest", "natur"],
    25: ["fashion", "beauti", "pose", "model", "eleg", "hair", "skirt", "dress", "style", "studio"],
    26: ["hope", "pray", "funki", "religion", "billboard", "charact", "religi", "boot", "prayer", "cultur"],
    27: ["flower", "bouquet", "golden", "bride", "fight", "box", "move", "glove", "filter", "wild"],
    28: ["costum", "tradit", "halloween", "arabian", "fantasi", "carniv", "dress", "cultur", "mysteri", "primari"],
    29: ["set", "nutrit", "appl", "vitamin", "choos", "garland", "peel", "start", "knitwear", "individu"],
    30: ["real", "loss", "swimsuit", "vietnames", "villag", "agent", "center", "measur", "fabric", "reject"],
    31: ["innoc", "small", "childhood", "cute", "sweet", "play", "newborn", "beauti", "face", "happi"],
    32: ["shock", "surpris", "mouth", "confus", "shade", "fear", "express", "cover", "open", "excit"],
    33: ["advertis", "engag", "length", "blank", "quarter", "jump", "copi", "inform", "size", "plank"],
    34: ["achiev", "scream", "excit", "shout", "celebr", "success", "express", "aggress", "fist", "frustrat"],
    35: ["skin", "clean", "care", "fresh", "treatment", "health", "beauti", "healthi", "clear", "perfect"],
    36: ["seat", "tie", "chair", "wooden", "floor", "barefoot", "wife", "door", "housewif", "wood"],
    37: ["franc", "money", "win", "strip", "ball", "credit", "financ", "card", "currenc", "cash"],
    38: ["headshot", "dream", "hair", "view", "candid", "real", "focus", "foreground", "look", "imagin"],
    39: ["structur", "floral", "humor", "pattern", "tongu", "rock", "gold", "welcom", "stick", "sound"],
    40: ["internet", "laptop", "technolog", "digit", "tablet", "onlin", "communic", "wireless", "connect", "busi"],
    41: ["friend", "protect", "mask", "covid-19", "virus", "epidem", "diseas", "beverag", "medic", "divers"],
    42: ["coffe", "drink", "break", "cafe", "aspir", "electron", "exhaust", "restaur", "north", "downtown"],
    43: ["shop", "custom", "sale", "buy", "retail", "store", "purchas", "contact", "shopahol", "consumer"],
    44: ["observ", "singl", "teeth", "inform", "express", "confid", "emot", "posit", "studio", "cheer"],
    45: ["spring", "natur", "summer", "beach", "outdoor", "park", "grass", "vacat", "beauti", "activ"],
    46: ["labor", "construct", "engin", "industri", "muslim", "helmet", "tool", "safeti", "worker", "architect"],
    47: ["shirt", "cloth", "jean", "fashion", "studio", "casual", "handsom", "model", "pose", "style"],
    48: ["seduct", "swim", "lingeri", "underwear", "pool", "simplic", "bikini", "water", "culinari", "automobil"],
    49: ["music", "listen", "headphon", "danc", "perform", "nerd", "dancer", "teacher", "entertain", "audio"],
    50: ["object", "blow", "cloud", "wind", "bubbl", "kiss", "disabl", "solitud", "shampoo", "soap"],
    51: ["facad", "individu", "figur", "save", "invest", "retir", "economi", "inform", "chic", "account"],
    52: ["interior", "home", "room", "domest", "hous", "indoor", "live", "relax", "comfort", "sofa"],
    53: ["near", "button", "window", "businesswear", "teamwork", "cocktail", "binocular", "smoke", "press", "colleagu"],
    54: ["action", "time", "applic", "tattoo", "neckti", "textur", "watch", "clock", "histor", "wheel"],
    55: ["free", "anim", "relationship", "friendship", "togeth", "girlfriend", "pet", "famili", "coupl", "flirt"],
    56: ["daughter", "sick", "servic", "packag", "overweight", "parent", "deliveri", "transport", "unhealthi", "order"],
    57: ["satisfact", "collar", "secretari", "star", "well-dress", "reflect", "straw", "vest", "orient", "memori"],
    58: ["parti", "bald", "birthday", "instrument", "faith", "groom", "celebr", "music", "christian", "musician"],
    59: ["christma", "celebr", "present", "gift", "holiday", "santa", "decor", "festiv", "winter", "decemb"],
    60: ["authent", "game", "scienc", "virtual", "placard", "help", "milk", "innov", "templat", "brutal"],
    61: ["level", "infant", "plain", "artist", "paint", "race", "set", "draw", "fold", "mix"],
    62: ["offer", "sexual", "ident", "stone", "contain", "actor", "breast", "rear", "partnership", "ancient"],
    63: ["phone", "mobil", "communic", "telephon", "technolog", "messag", "talk", "smart", "text", "wireless"],
}

PREFIX = "SegmentHelper_T"
SOURCE_TABLE = "SegmentBig_isface"
DEFAULT_BUFFER_POOL = 8053063680
DEFAULT_CHUNK_SIZE = 500000
MAX_RETRIES = 5
# 2006 gone away, 2013 lost connection, 2003 can't connect, 1205 lock wait, 1213 deadlock
RETRYABLE_CODES = {2006, 2013, 2003, 1205, 1213}


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def validate_unix_socket(db_cfg):
    socket_path = db_cfg.get("unix_socket")
    if not socket_path:
        raise RuntimeError(
            "MySQL unix_socket is empty in DataIO db config. "
            "Check [local_settings].unix_socket in config.ini."
        )
    if not os.path.exists(socket_path):
        raise RuntimeError(
            f"MySQL unix_socket path does not exist: {socket_path}. "
            "Check [local_settings].unix_socket in config.ini and that MySQL is running."
        )


def get_engine():
    io = DataIO()
    db = io.db
    validate_unix_socket(db)
    return create_engine(
        "mysql+pymysql://{user}:{pw}@/{db}?unix_socket={socket}".format(
            user=db["user"],
            pw=db["pass"],
            db=db["name"],
            socket=db["unix_socket"],
        ),
        poolclass=NullPool,
    )


def table_name(topic_id):
    return f"{PREFIX}{topic_id}_{TOPICS[topic_id][0]}"


def table_marker(topic_id):
    return f"takingstock_topic_helper_v1:{topic_id}"


def run_with_retry(engine, fn, description):
    """Run fn(conn) in a fresh transaction, reconnecting on transient errors."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with engine.begin() as conn:
                conn.execute(text("SET SESSION wait_timeout = 86400"))
                conn.execute(text("SET SESSION net_read_timeout = 86400"))
                conn.execute(text("SET SESSION net_write_timeout = 86400"))
                try:
                    conn.execute(text("SET SESSION max_execution_time = 0"))
                except OperationalError:
                    pass
                return fn(conn)
        except OperationalError as e:
            code = getattr(getattr(e, "orig", None), "args", [None])[0]
            if code not in RETRYABLE_CODES or attempt == MAX_RETRIES:
                raise
            wait = min(30 * attempt, 300)
            log(f"{description}: transient error {code}, retry {attempt}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)


def set_buffer_pool(engine, size):
    def _set(conn):
        conn.execute(text(f"SET GLOBAL innodb_buffer_pool_size = {int(size)}"))

    try:
        run_with_retry(engine, _set, "buffer pool")
        log(f"innodb_buffer_pool_size set to {size}")
    except Exception as e:
        log(f"WARNING: could not set innodb_buffer_pool_size ({e}); continuing")


def find_existing_tables(conn, topic_id):
    return conn.execute(
        text(
            "SELECT TABLE_NAME, TABLE_COMMENT, ENGINE FROM information_schema.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE() "
            "AND LEFT(TABLE_NAME, CHAR_LENGTH(:prefix)) = :prefix"
        ),
        {"prefix": f"{PREFIX}{topic_id}_"},
    ).fetchall()


def has_unique_image_id(conn, tbl):
    rows = conn.execute(text(f"SHOW INDEX FROM `{tbl}`")).fetchall()
    # columns: Table, Non_unique, Key_name, Seq_in_index, Column_name, ...
    by_key = {}
    for r in rows:
        by_key.setdefault(r[2], []).append((r[3], r[4], r[1]))
    for cols in by_key.values():
        if len(cols) == 1 and cols[0][1] == "image_id" and cols[0][2] == 0:
            return True
    return False


def create_table_sql(tbl, topic_id):
    return (
        f"CREATE TABLE `{tbl}` (\n"
        "    seg_image_id int NOT NULL AUTO_INCREMENT PRIMARY KEY,\n"
        "    image_id INTEGER,\n"
        "    UNIQUE KEY uq_image_id (image_id),\n"
        "    FOREIGN KEY (image_id) REFERENCES Images(image_id)\n"
        f") ENGINE=InnoDB COMMENT='{table_marker(topic_id)}'"
    )


INSERT_SQL = """
INSERT IGNORE INTO `{tbl}` (image_id)
SELECT DISTINCT e.image_id
FROM Encodings e
JOIN Images i ON i.image_id = e.image_id
JOIN ImagesTopics it ON it.image_id = e.image_id
INNER JOIN {src} sb ON i.image_id = sb.image_id
WHERE e.is_body = 1 AND e.is_face = 1
  AND it.topic_id = :topic_id
  AND e.image_id >= :lo AND e.image_id < :hi
"""


def populate(engine, tbl, topic_id, chunk_size, dry_run, table_exists):
    bounds = run_with_retry(
        engine,
        lambda c: c.execute(
            text(f"SELECT MIN(image_id), MAX(image_id) FROM {SOURCE_TABLE}")
        ).fetchone(),
        "source bounds",
    )
    src_min, src_max = bounds
    if src_min is None:
        log(f"{tbl}: {SOURCE_TABLE} is empty, nothing to do")
        return
    last = None
    if table_exists:
        last = run_with_retry(
            engine,
            lambda c: c.execute(text(f"SELECT MAX(image_id) FROM `{tbl}`")).scalar(),
            "resume point",
        )
    # restart at the last stored id (inclusive); INSERT IGNORE makes overlap harmless
    start = max(src_min, last) if last is not None else src_min
    if last is not None:
        log(f"{tbl}: resuming from image_id {start}")

    lo = start
    total_chunks = (src_max - start) // chunk_size + 1
    chunk_no = 0
    while lo <= src_max:
        hi = lo + chunk_size
        chunk_no += 1
        sql = INSERT_SQL.format(tbl=tbl, src=SOURCE_TABLE)
        if dry_run:
            log(f"[dry-run] {tbl} chunk {chunk_no}/{total_chunks}: image_id [{lo}, {hi})")
            if chunk_no == 1:
                print(sql.replace(":topic_id", str(topic_id)).replace(":lo", str(lo)).replace(":hi", str(hi)))
            lo = hi
            if chunk_no >= 1:
                break
            continue
        t0 = time.time()
        params = {"topic_id": topic_id, "lo": lo, "hi": hi}
        inserted = run_with_retry(
            engine, lambda c: c.execute(text(sql), params).rowcount, f"{tbl} chunk {chunk_no}"
        )
        log(
            f"{tbl}: chunk {chunk_no}/{total_chunks} [{lo}, {hi}) "
            f"+{inserted} rows in {time.time() - t0:.1f}s"
        )
        lo = hi


def process_topic(engine, topic_id, chunk_size, dry_run, add_unique_to_existing):
    tbl = table_name(topic_id)
    existing = run_with_retry(
        engine, lambda c: find_existing_tables(c, topic_id), "check existing"
    )
    managed = (
        len(existing) == 1
        and existing[0][0].casefold() == tbl.casefold()
        and existing[0][1] == table_marker(topic_id)
    )
    if existing and not managed:
        log(f"T{topic_id}: existing table(s) {[row[0] for row in existing]}, skipping")
        if add_unique_to_existing:
            for name, _, _ in existing:
                def _add(conn, name=name):
                    if has_unique_image_id(conn, name):
                        return "already has unique key"
                    sql = f"ALTER TABLE `{name}` ADD UNIQUE KEY uq_image_id (image_id)"
                    if dry_run:
                        return f"[dry-run] {sql}"
                    conn.execute(text(sql))
                    return "unique key added"

                log(f"{name}: {run_with_retry(engine, _add, 'add unique')}")
        return None

    if managed:
        tbl, _, storage_engine = existing[0]
        if not storage_engine or storage_engine.lower() != "innodb":
            raise RuntimeError(f"{tbl}: cannot resume without InnoDB transactions")
        if not run_with_retry(engine, lambda c: has_unique_image_id(c, tbl), "check unique key"):
            raise RuntimeError(f"{tbl}: cannot resume without a unique key on image_id")
        log(f"{tbl}: resuming script-managed table")
    elif dry_run:
        log(f"[dry-run] {create_table_sql(tbl, topic_id)}")
    else:
        run_with_retry(engine, lambda c: c.execute(text(create_table_sql(tbl, topic_id))), f"create {tbl}")
        log(f"{tbl}: ready")
    populate(engine, tbl, topic_id, chunk_size, dry_run, managed or not dry_run)
    if dry_run:
        return None
    count = run_with_retry(
        engine, lambda c: c.execute(text(f"SELECT COUNT(*) FROM `{tbl}`")).scalar(), "count"
    )
    log(f"{tbl}: complete, {count} rows")
    return tbl, count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topics", type=str, default=None, help="comma-separated topic ids (default: all 0-63)")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="image_id range per INSERT")
    parser.add_argument("--buffer-pool-size", type=int, default=DEFAULT_BUFFER_POOL, help="bytes; 0 to skip")
    parser.add_argument("--add-unique-to-existing", action="store_true",
                        help="add UNIQUE KEY on image_id to existing helper tables (no data changes)")
    parser.add_argument("--dry-run", action="store_true", help="print SQL, change nothing")
    args = parser.parse_args()

    topic_ids = sorted(TOPICS) if not args.topics else [int(t) for t in args.topics.split(",")]
    unknown = [t for t in topic_ids if t not in TOPICS]
    if unknown:
        parser.error(f"unknown topic ids: {unknown}")
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")

    engine = get_engine()
    if args.buffer_pool_size and not args.dry_run:
        set_buffer_pool(engine, args.buffer_pool_size)

    results = []
    for topic_id in topic_ids:
        res = process_topic(engine, topic_id, args.chunk_size, args.dry_run, args.add_unique_to_existing)
        if res:
            results.append(res)

    log("Summary of tables built this run:")
    for tbl, count in results:
        log(f"  {tbl}: {count} rows")


if __name__ == "__main__":
    main()
