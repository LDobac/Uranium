#pragma once

#include "uranium/abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define UR_PROTOCOL_VERSION 7u
#define UR_MSG_MAGIC 0x4D52555Au
#define UR_GAME_VERSION_LEN 32
#define UR_MAP_NAME_LEN 64
#define UR_PLAYER_NAME_LEN 32
#define UR_MAX_SURRENDER_CHAT 80
#define UR_ID_NONE (-1)
#define UR_POS_NONE 0xFFFFu
#define UR_FRAME_NONE 0xFFFFFFFFu
#define UR_UNIT_TYPE_COUNT 234
#define UR_FLAG_LOADED (1u << 9)
#define UR_FLAG_ATTACK_FRAME (1u << 16)
#define UR_FLAG_STARTING_ATTACK (1u << 17)
#define UR_FLAG_HALLUCINATION (1u << 18)

#define UR_MSG_HELLO 1u
#define UR_MSG_GAME_INFO 2u
#define UR_MSG_PRIVILEGED 3u
#define UR_MSG_RAW_FRAME 4u
#define UR_MSG_ACT 5u
#define UR_MSG_GAME_END 6u

#define UR_BACKEND_OPENBW 0u
#define UR_BACKEND_REMASTERED 1u
#define UR_MODE_LOCKSTEP 0u
#define UR_MODE_REALTIME 1u

#define UR_END_ELIMINATION 0u
#define UR_END_SURRENDER 1u
#define UR_END_TIME_LIMIT_DRAW 2u
#define UR_END_AGENT_TIMEOUT 3u
#define UR_END_ABORTED 4u

#define UR_EV_CREATE 0u
#define UR_EV_DESTROY 1u
#define UR_EV_MORPH 2u
#define UR_EV_DISCOVER 3u
#define UR_EV_EVADE 4u
#define UR_EV_NUKE 5u
#define UR_EV_CMD_FAILED 6u
#define UR_EV_UNIT_REJECTED 7u

#define UR_CMD_UNIT 0u
#define UR_CMD_BUILD 1u
#define UR_CMD_BUILD_ADDON 2u
#define UR_CMD_TRAIN 3u
#define UR_CMD_MORPH 4u
#define UR_CMD_RESEARCH 5u
#define UR_CMD_UPGRADE 6u
#define UR_CMD_CANCEL 7u
#define UR_CMD_SET_RALLY 8u

#define UR_ORD_MOVE 0u
#define UR_ORD_ATTACK 1u
#define UR_ORD_PATROL 2u
#define UR_ORD_HOLD 3u
#define UR_ORD_STOP 4u
#define UR_ORD_RIGHT_CLICK 5u
#define UR_ORD_SIEGE 6u
#define UR_ORD_UNSIEGE 7u
#define UR_ORD_CLOAK 8u
#define UR_ORD_DECLOAK 9u
#define UR_ORD_BURROW 10u
#define UR_ORD_UNBURROW 11u
#define UR_ORD_LIFT 12u
#define UR_ORD_LAND 13u
#define UR_ORD_LOAD 14u
#define UR_ORD_UNLOAD_ALL 15u
#define UR_ORD_REPAIR 16u
#define UR_ORD_GATHER 17u
#define UR_ORD_RETURN_CARGO 18u
#define UR_ORD_USE_TECH 19u
#define UR_ORD_UNLOAD 20u

#define UR_CANCEL_CONSTRUCTION 0u
#define UR_CANCEL_TRAIN 1u
#define UR_CANCEL_RESEARCH 2u
#define UR_CANCEL_UPGRADE 3u
#define UR_CANCEL_ADDON 4u
#define UR_CANCEL_MORPH 5u

#define UR_MSG_OK 0
#define UR_MSG_ERR_SHORT (-1)
#define UR_MSG_ERR_MAGIC (-2)
#define UR_MSG_ERR_VERSION (-3)
#define UR_MSG_ERR_SIZE (-4)
#define UR_MSG_ERR_KIND (-5)
#define UR_MSG_ERR_FIELD (-6)
#define UR_MSG_ERR_ARRAY (-7)

typedef struct UrMsgHeader {
    uint32_t magic;
    uint32_t protocol_version;
    uint32_t kind;
    uint32_t size;
} UrMsgHeader;

typedef struct UrArray {
    uint32_t off;
    uint32_t n;
    uint32_t rec_size;
    uint32_t reserved;
} UrArray;

typedef struct UrHello {
    UrMsgHeader header;
    uint64_t game_id;
    uint8_t backend;
    uint8_t mode;
    uint8_t slot;
    uint8_t reserved;
    char game_version[UR_GAME_VERSION_LEN];
} UrHello;

typedef struct UrPlayerStateRec {
    int32_t minerals;
    int32_t gas;
    uint16_t supply_used;
    uint16_t supply_total;
    uint8_t upgrades[63];
    uint8_t reserved[5];
    uint64_t tech;
    uint64_t researching;
    uint64_t upgrading;
} UrPlayerStateRec;

typedef struct UrUnitRec {
    uint32_t id;
    uint8_t owner;
    uint8_t angle;
    uint16_t type;
    uint16_t x;
    uint16_t y;
    int16_t vx;
    int16_t vy;
    uint16_t hp;
    uint16_t shield;
    uint16_t energy;
    uint16_t order;
    int32_t order_target;
    int32_t order_x;
    int32_t order_y;
    uint8_t ground_cd;
    uint8_t air_cd;
    uint8_t spell_cd;
    uint8_t spider_mines;
    uint32_t flags;
    uint16_t build_queue[5];
    uint16_t remaining_train;
    uint16_t remaining_build;
    uint16_t remaining_research;
    uint16_t resources;
    uint16_t reserved;
    int32_t loaded_in;
    uint16_t timers[8];
    uint8_t blind;
    uint8_t parasite;
    uint8_t nuke_armed;
    uint8_t has_addon;
    uint16_t kill_count;
    uint16_t build_type;
    uint8_t secondary_order;
    uint8_t order_timer;
    uint8_t acid_spores;
    uint8_t interceptors;
    uint8_t scarabs;
    uint8_t reserved2;
    uint16_t rally_x;
    uint16_t rally_y;
    uint16_t reserved3;
    int32_t target;
    int32_t build_unit;
    int32_t addon;
    int32_t nydus_exit;
    int32_t hatchery;
    int32_t power_up;
} UrUnitRec;

typedef struct UrEventRec {
    uint8_t kind;
    uint8_t command;
    uint16_t unit_type;
    int32_t unit;
    int32_t x;
    int32_t y;
} UrEventRec;

typedef struct UrEffectRec {
    uint16_t bullet_type;
    uint16_t x;
    uint16_t y;
    uint16_t reserved;
    int32_t remaining;
    int32_t owner;
    int32_t source;
    int32_t target;
    uint16_t target_x;
    uint16_t target_y;
    int16_t vx;
    int16_t vy;
    uint8_t angle;
    uint8_t reserved2[3];
} UrEffectRec;

typedef struct UrPlayerScoreRec {
    uint32_t unit_score;
    uint32_t kill_score;
    uint32_t building_score;
    uint32_t razing_score;
    uint32_t gathered_minerals;
    uint32_t gathered_gas;
    uint32_t spent_minerals;
    uint32_t spent_gas;
    uint32_t repaired_minerals;
    uint32_t repaired_gas;
} UrPlayerScoreRec;

typedef struct UrTypeCountRec {
    uint16_t type;
    uint16_t count;
} UrTypeCountRec;

typedef struct UrPlayerRec {
    uint8_t id;
    uint8_t race;
    uint8_t is_self;
    uint8_t is_enemy;
    int32_t start_x;
    int32_t start_y;
    char name[UR_PLAYER_NAME_LEN];
} UrPlayerRec;

typedef struct UrCmdRec {
    uint8_t kind;
    uint8_t order;
    uint8_t queued;
    uint8_t cancel_kind;
    int32_t unit;
    int32_t target_unit;
    int32_t x;
    int32_t y;
    uint16_t type;
    uint16_t n_units;
    uint32_t units_offset;
} UrCmdRec;

typedef struct UrGameInfoMsg {
    UrMsgHeader header;
    uint8_t map_hash[32];
    char map_name[UR_MAP_NAME_LEN];
    uint16_t width_tiles;
    uint16_t height_tiles;
    uint8_t self_player;
    uint8_t reserved[3];
    UrArray players;
    UrArray walkable;
    UrArray buildable;
    UrArray ground_height;
    UrArray start_locations;
} UrGameInfoMsg;

typedef struct UrPrivilegedMsg {
    UrMsgHeader header;
    uint32_t frame;
    uint32_t reserved;
    UrPlayerStateRec enemy;
    UrArray completed;
    UrArray in_production;
} UrPrivilegedMsg;

typedef struct UrRawFrameMsg {
    UrMsgHeader header;
    uint32_t frame;
    uint16_t width_tiles;
    uint16_t height_tiles;
    UrPlayerStateRec self_state;
    UrPlayerScoreRec self_score;
    UrArray units;
    UrArray events;
    UrArray effects;
    UrArray visibility;
    UrArray explored;
    UrArray creep;
    UrArray killed_counts;
    UrArray dead_counts;
} UrRawFrameMsg;

typedef struct UrActMsg {
    UrMsgHeader header;
    uint32_t advance_frames;
    uint32_t valid_until_frame;
    uint8_t surrender;
    uint8_t reserved[7];
    UrArray cmds;
    UrArray unit_pool;
    UrArray surrender_chat;
} UrActMsg;

typedef struct UrGameEndMsg {
    UrMsgHeader header;
    int32_t winner;
    uint32_t frame;
    uint8_t reason;
    uint8_t has_stats;
    uint8_t reserved[6];
    uint32_t game_frames;
    uint32_t observations;
    double game_time_ms;
    double agent_wait_ms;
    double serialize_us_p99;
    UrArray final_frame;
} UrGameEndMsg;

UR_API void ur_msg_header_init(UrMsgHeader* h, uint32_t kind, uint32_t size);
UR_API int32_t ur_msg_check(const void* msg, uint64_t len);
UR_API int32_t ur_hello_check(const void* msg, uint64_t len);
UR_API int64_t ur_msg_reencode(const void* msg, uint64_t len, void* out, uint64_t cap);
UR_API uint32_t ur_events_sort(UrEventRec* ev, uint32_t n);

#ifdef __cplusplus
}
#endif
