// TMRL Bridge: lockstep socket link between TMInterface 2.x and the Python
// environment in tmnf_rl/env.
//
// Install: copy this file to Documents/TMInterface/Plugins/
// (or run `python -m tmnf_rl.tools.install_plugin`).
//
// The plugin listens on 127.0.0.1:<tmrl_port> (default 8478). Launch the game
// with /configstring="set tmrl_port N" to run several instances side by side.
//
// Protocol (all values little-endian, every message starts with an int32 tag):
//   plugin -> Python: SHello, SStep, SResponse
//   Python -> plugin: the C* commands below
// Every SHello / SStep blocks the game until Python sends CContinue, so the
// controller acts on exact simulation ticks regardless of the game speed.
// Keep this file in sync with tmnf_rl/env/protocol.py and tmnf_rl/env/state.py.

const int PROTOCOL_VERSION = 2;  // 2: CSaveSlot, CRewindSlot
const string HOST = "127.0.0.1";

enum TmrlMsg {
    SHello = 1,
    SStep = 2,
    SResponse = 3,

    CContinue = 10,
    CSetInputs = 11,
    CSetSteer = 12,
    CSetSpeed = 13,
    CSetStepPeriod = 14,
    CSetTimeout = 15,
    CExecute = 16,
    CGetState = 17,
    CSaveState = 18,
    CRewind = 19,
    CGiveUp = 20,
    CGetMap = 21,
    CToggleUI = 22,
    CDisconnect = 23,
    CPing = 24,
    CSaveSlot = 25,
    CRewindSlot = 26
}

// Number of int32 and float32 values in a state block (see WriteState).
const int STATE_INTS = 20;
const int STATE_FLOATS = 30;

Net::Socket@ server = null;
Net::Socket@ client = null;
uint16 port = 0;
bool helloPending = false;

uint timeoutMs = 10000;   // drop Python if it stays silent this long
int stepPeriod = 50;      // ms of race time between SStep messages
int cpTarget = -1;        // checkpoint target from the last checkpoint callback
int finishTime = -1;      // race time of the finish, -1 while not finished

// Savestates kept inside the game (CSaveSlot / CRewindSlot), never serialized: they let
// tools/check_savestate tell whether the byte round trip of CSaveState / CRewind loses state.
const int SLOT_COUNT = 16;
array<SimulationState@> slots(SLOT_COUNT);

// ---------------------------------------------------------------------------
// Connection management
// ---------------------------------------------------------------------------

void StartListening()
{
    uint16 wanted = uint16(GetVariableDouble("tmrl_port"));
    if (@server !is null && wanted == port) {
        return;
    }

    DropClient();
    port = wanted;
    @server = Net::Socket();
    if (server.Listen(HOST, port)) {
        log("TMRL Bridge: listening on " + HOST + ":" + port);
    } else {
        log("TMRL Bridge: could not listen on port " + port + " (already in use?)", Severity::Error);
        @server = null;
    }
}

void DropClient()
{
    if (@client is null) {
        return;
    }
    @client = null;
    helloPending = false;
    finishTime = -1;

    // Release the controls so the car does not keep driving on its own, and
    // return to normal speed: an unattended race at 10-30x keeps the game too
    // busy to answer Windows, which then marks the window "Not Responding".
    auto@ sim = GetSimulationManager();
    if (sim.InRace) {
        sim.SetInputState(InputType::Left, 0);
        sim.SetInputState(InputType::Right, 0);
        sim.SetInputState(InputType::Up, 0);
        sim.SetInputState(InputType::Down, 0);
        sim.SetInputState(InputType::Steer, 0);
        // Restart the race: a car left mid-race (e.g. in the final jump) coasts over the line on its
        // own, the game then finishes for real, and a lap that beats the session's best opens the
        // "new personal record" dialog, which ignores posted input and leaves the next client
        // waiting for a race (seen 2026-12-06). A restarted car waits at the start.
        sim.GiveUp();
    }
    sim.SetSpeed(1.0f);
    log("TMRL Bridge: client disconnected");
}

// Busy-waits until `bytes` bytes can be read. Drops the client on timeout.
bool Need(uint bytes)
{
    uint64 start = Time::Now;
    while (client.Available < bytes) {
        if (Time::Now - start > uint64(timeoutMs)) {
            log("TMRL Bridge: incomplete message from Python, dropping client", Severity::Warning);
            DropClient();
            return false;
        }
    }
    return true;
}

// Serves commands until Python sends CContinue. Returns false if the client
// was dropped (timeout, disconnect or protocol error).
bool ServeUntilContinue()
{
    uint64 start = Time::Now;
    while (@client !is null) {
        if (client.Available >= 4) {
            int msg = client.ReadInt32();
            if (msg == TmrlMsg::CContinue) {
                return true;
            }
            if (!Handle(msg)) {
                return false;
            }
            start = Time::Now;
        } else if (Time::Now - start > uint64(timeoutMs)) {
            log("TMRL Bridge: no reply from Python for " + timeoutMs + " ms, dropping client", Severity::Warning);
            DropClient();
            return false;
        }
    }
    return false;
}

// Serves whatever is already queued without blocking (used outside a race
// step, e.g. while in the menus).
void ServeAvailable()
{
    while (@client !is null && client.Available >= 4) {
        int msg = client.ReadInt32();
        if (msg == TmrlMsg::CContinue) {
            continue;  // nothing is waiting on it
        }
        if (!Handle(msg)) {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// Commands
// ---------------------------------------------------------------------------

bool Handle(int msg)
{
    auto@ sim = GetSimulationManager();

    switch (msg) {
        case TmrlMsg::CSetInputs: {
            if (!Need(4)) return false;
            bool left = client.ReadUint8() > 0;
            bool right = client.ReadUint8() > 0;
            bool up = client.ReadUint8() > 0;
            bool down = client.ReadUint8() > 0;
            if (sim.InRace) {
                sim.SetInputState(InputType::Left, left ? 1 : 0);
                sim.SetInputState(InputType::Right, right ? 1 : 0);
                sim.SetInputState(InputType::Up, up ? 1 : 0);
                sim.SetInputState(InputType::Down, down ? 1 : 0);
            }
            return true;
        }

        case TmrlMsg::CSetSteer: {
            if (!Need(4)) return false;
            int steer = client.ReadInt32();
            if (sim.InRace) {
                sim.SetInputState(InputType::Steer, steer);
            }
            return true;
        }

        case TmrlMsg::CSetSpeed: {
            if (!Need(4)) return false;
            sim.SetSpeed(client.ReadFloat());
            return true;
        }

        case TmrlMsg::CSetStepPeriod: {
            if (!Need(4)) return false;
            int period = client.ReadInt32();
            stepPeriod = Math::Max(10, (period / 10) * 10);
            return true;
        }

        case TmrlMsg::CSetTimeout: {
            if (!Need(4)) return false;
            timeoutMs = client.ReadUint32();
            return true;
        }

        case TmrlMsg::CExecute: {
            if (!Need(4)) return false;
            int length = client.ReadInt32();
            if (!Need(uint(length))) return false;
            ExecuteCommand(client.ReadString(uint(length)));
            return true;
        }

        case TmrlMsg::CGetState: {
            client.Write(int(TmrlMsg::SResponse));
            WriteState(sim);
            return true;
        }

        case TmrlMsg::CSaveState: {
            client.Write(int(TmrlMsg::SResponse));
            if (sim.InRace) {
                auto@ data = sim.SaveState().ToArray();
                client.Write(int(data.Length));
                client.Write(data);
            } else {
                client.Write(int(0));
            }
            return true;
        }

        case TmrlMsg::CRewind: {
            if (!Need(4)) return false;
            int length = client.ReadInt32();
            if (!Need(uint(length))) return false;
            auto@ data = client.ReadBytes(uint(length));
            int ok = 0;
            if (sim.InRace && length > 0) {
                SimulationState state(data);
                sim.RewindToState(state);
                finishTime = -1;
                ok = 1;
            }
            client.Write(int(TmrlMsg::SResponse));
            client.Write(ok);
            return true;
        }

        case TmrlMsg::CSaveSlot: {
            if (!Need(4)) return false;
            int slot = client.ReadInt32();
            int ok = 0;
            if (sim.InRace && slot >= 0 && slot < SLOT_COUNT) {
                @slots[slot] = sim.SaveState();
                ok = 1;
            }
            client.Write(int(TmrlMsg::SResponse));
            client.Write(ok);
            return true;
        }

        case TmrlMsg::CRewindSlot: {
            if (!Need(4)) return false;
            int slot = client.ReadInt32();
            int ok = 0;
            if (sim.InRace && slot >= 0 && slot < SLOT_COUNT && @slots[slot] !is null) {
                sim.RewindToState(slots[slot]);
                finishTime = -1;
                ok = 1;
            }
            client.Write(int(TmrlMsg::SResponse));
            client.Write(ok);
            return true;
        }

        case TmrlMsg::CGiveUp: {
            if (sim.InRace) {
                sim.GiveUp();
            }
            finishTime = -1;
            return true;
        }

        case TmrlMsg::CGetMap: {
            string name = "";
            string uid = "";
            auto@ challenge = GetCurrentChallenge();
            if (@challenge !is null) {
                name = challenge.Name;
                uid = challenge.Uid;
            }
            client.Write(int(TmrlMsg::SResponse));
            client.Write(int(name.Length));
            client.Write(name);
            client.Write(int(uid.Length));
            client.Write(uid);
            return true;
        }

        case TmrlMsg::CToggleUI: {
            if (!Need(4)) return false;
            ToggleRaceInterface(client.ReadInt32() != 0);
            return true;
        }

        case TmrlMsg::CDisconnect: {
            DropClient();
            return false;
        }

        case TmrlMsg::CPing: {
            client.Write(int(TmrlMsg::SResponse));
            client.Write(int(GetCurrentGameState()));
            client.Write(int(sim.InRace ? 1 : 0));
            client.Write(sim.InRace ? sim.RaceTime : 0);
            return true;
        }
    }

    log("TMRL Bridge: unknown message " + msg + ", dropping client", Severity::Error);
    DropClient();
    return false;
}

// ---------------------------------------------------------------------------
// State block
// ---------------------------------------------------------------------------

void WriteVec3(const vec3&in v)
{
    client.Write(v.x);
    client.Write(v.y);
    client.Write(v.z);
}

void WriteWheelInts(TM::SceneVehicleCar::SimulationWheel@ wheel)
{
    client.Write(int(wheel.RTState.HasGroundContact ? 1 : 0));
    client.Write(int(wheel.RTState.IsSliding ? 1 : 0));
    client.Write(int(wheel.RTState.ContactMaterialId));
}

// Layout (must match STATE_FORMAT in tmnf_rl/env/state.py):
//   int32 x 20: race_time, tick_time, in_race, cp_count, cp_target,
//               finish_time, gear, lateral_contact,
//               then (contact, sliding, material) for FL, FR, BL, BR
//   float x 30: position[3], rotation rows x/y/z [9], linear_speed[3],
//               angular_speed[3], local_speed[3], rpm, input_steer,
//               input_gas, input_brake, turning_rate, damper FL/FR/BL/BR
void WriteState(SimulationManager@ sim)
{
    if (!sim.InRace || sim.SceneVehicleCar is null) {
        for (int i = 0; i < STATE_INTS; i++) {
            client.Write(int(0));
        }
        for (int i = 0; i < STATE_FLOATS; i++) {
            client.Write(float(0));
        }
        return;
    }

    TM::PlayerInfo@ player = sim.PlayerInfo;
    TM::SceneVehicleCar@ car = sim.SceneVehicleCar;
    TM::HmsDyna@ dyna = sim.Dyna;
    SimulationWheels@ wheels = sim.Wheels;

    client.Write(sim.RaceTime);
    client.Write(sim.TickTime);
    client.Write(int(1));
    client.Write(int(player.CurCheckpointCount));
    client.Write(cpTarget);
    client.Write(finishTime);
    client.Write(car.CarEngine.Gear);
    client.Write(int(car.HasAnyLateralContact ? 1 : 0));
    WriteWheelInts(wheels.FrontLeft);
    WriteWheelInts(wheels.FrontRight);
    WriteWheelInts(wheels.BackLeft);
    WriteWheelInts(wheels.BackRight);

    iso4 location = dyna.CurrentState.Location;
    WriteVec3(location.Position);
    WriteVec3(location.Rotation.x);
    WriteVec3(location.Rotation.y);
    WriteVec3(location.Rotation.z);
    WriteVec3(dyna.CurrentState.LinearSpeed);
    WriteVec3(dyna.CurrentState.AngularSpeed);
    WriteVec3(car.CurrentLocalSpeed);
    client.Write(car.CarEngine.ActualRPM);
    client.Write(car.InputSteer);
    client.Write(car.InputGas);
    client.Write(car.InputBrake);
    client.Write(car.TurningRate);
    client.Write(wheels.FrontLeft.RTState.DamperAbsorbVal);
    client.Write(wheels.FrontRight.RTState.DamperAbsorbVal);
    client.Write(wheels.BackLeft.RTState.DamperAbsorbVal);
    client.Write(wheels.BackRight.RTState.DamperAbsorbVal);
}

// ---------------------------------------------------------------------------
// TMInterface callbacks
// ---------------------------------------------------------------------------

void OnRunStep(SimulationManager@ sim)
{
    if (@client is null || helloPending) {
        return;
    }

    // Sync on every control tick, and on every tick once the race is over
    // (RaceTime stops advancing after the finish).
    int raceTime = sim.RaceTime;
    if (raceTime % stepPeriod != 0 && sim.TickTime <= raceTime) {
        return;
    }

    client.Write(int(TmrlMsg::SStep));
    WriteState(sim);
    ServeUntilContinue();
}

void OnCheckpointCountChanged(SimulationManager@ sim, int current, int target)
{
    if (@client is null) {
        return;
    }
    cpTarget = target;
    if (current == target || sim.PlayerInfo.RaceFinished) {
        if (finishTime < 0) {
            finishTime = sim.RaceTime;
        }
        // Keep the race running so Python can rewind to a savestate instead
        // of the game ending the run on the finish screen.
        sim.PreventSimulationFinish();
    }
}

void Render()
{
    if (@server is null) {
        return;
    }

    // A new connection replaces the current client. Outside a race the plugin never learns that a
    // client went away (Net::Socket reports no disconnect, and only a race tick waits for it), so a
    // client lost there would otherwise keep every later connection waiting.
    auto@ incoming = server.Accept(0);
    if (@incoming !is null) {
        if (@client !is null) {
            log("TMRL Bridge: a new connection replaces the current client", Severity::Warning);
            DropClient();
        }
        @client = incoming;
        client.NoDelay = true;
        helloPending = true;
        log("TMRL Bridge: client connected from " + client.RemoteIP);
    }
    if (@client is null) {
        return;
    }

    if (helloPending) {
        // Commands like `map` do not work during start-up, so wait for the menus.
        if (GetCurrentGameState() == TM::GameState::StartUp) {
            return;
        }
        helloPending = false;
        client.Write(int(TmrlMsg::SHello));
        client.Write(PROTOCOL_VERSION);
        client.Write(int(GetCurrentGameState()));
        ServeUntilContinue();
        return;
    }

    ServeAvailable();
}

void OnListenCommand(int fromTime, int toTime, const string&in commandLine, const array<string>&in args)
{
    StartListening();
}

void Main()
{
    RegisterVariable("tmrl_port", 8478.0);
    RegisterCustomCommand("tmrl_listen", "(Re)start the TMRL Bridge listener on tmrl_port", OnListenCommand);

    // Queued instead of called directly, so that a port given with
    // /configstring="set tmrl_port N" is applied before we read it.
    CommandList commands;
    commands.Content = "tmrl_listen";
    commands.Process();
}

void OnDisabled()
{
    DropClient();
    @server = null;
}

PluginInfo@ GetPluginInfo()
{
    PluginInfo info;
    info.Author = "tmnf-ai";
    info.Name = "TMRL Bridge";
    info.Description = "Lockstep socket bridge for training RL agents from Python";
    info.Version = "1.0";
    return info;
}
