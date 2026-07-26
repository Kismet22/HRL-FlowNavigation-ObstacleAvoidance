import java.util.*;
import org.apache.xmlrpc.*;
import java.util.concurrent.*;
import java.util.concurrent.Semaphore;
import com.alibaba.fastjson.JSONObject;

Pinball test;
SaveScalar dat;
SaveData veldata1;
SaveData veldata2;
SaveData veldata3;
SaveVectorField data;
float maxT;
PrintWriter output;

// -------------------------
// Global simulation config
// -------------------------
// original:
int Re = 500;
float uInf = 1.0f;
float chord = 1.0;
int resolution = 16, xLengths = 20, yLengths = 8, zoom = 100 / resolution;
float cylinderDiameter = 16.0f;
float flowReferenceDiameter = 16.0f;
float agentMajorAxis = 8.0f;
int plotTime = 20;
int picNum = 20;
int simNum = 1;
float tStep = .0075;
String datapath = "saved" + "/";
int EpisodeNum = 1;
int initTime = 1, callLearn = 16, act_num = 0;
int EpisodeTime = 60, ActionTime = 0; // TODO: actionTime = 5
float CT = 0, CL = 0, CP = 0, forceX = 0;
float AvgCT = 0, Avgeta = 0;
float AoA = 0, A = 0;
float y = 0, angle = 0;
PVector pos = new PVector();
PVector vel = new PVector();
float cost = 0, ref = 5, ave_reward = 0;
String p;
XmlRpcClient client;
WebServer server;
ArrayList<PVector> velvalue = new ArrayList<PVector>();
ArrayList<Float> CV15 = new ArrayList<Float>();
ArrayList<Float> CV30 = new ArrayList<Float>();
ArrayList<Float> CV50 = new ArrayList<Float>();
ArrayList<Float> surfacePressures;
int velcount = 0;
float[] ycoords;

int StepTime = 10, StepCount = 1; // used for adjust Ct avg length

// flow_info
boolean flowFlag = false;

float nextactionC = 0, nextactionB = 0, nextactionA = 0, nextactionAvel = 0, nextactionAoAvel = 0;
float formerA = 0, formerAoA = 0, formerAvel = 0, formerAoAvel = 0;
float[] NextAction = {nextactionA, nextactionB, nextactionC};
float[] FormalAction = {formerA, formerAvel, formerAoA, formerAoAvel};

// remote info exchange
ArrayList state = new ArrayList();
float[] action = new float[3];
float reward_buffer = 0;
Boolean done = false;
int reset_flag = 0;

private float[][] flowVelocityX;
private float[][] flowVelocityY;
PVector target = new PVector(150, 100);

// Semaphore to provide synchronization
Semaphore action_sem = new Semaphore(0);
Semaphore state_sem = new Semaphore(0);

String formatDiameterTag(float value) {
    if (abs(value - round(value)) < 1e-6) {
        return str(int(round(value)));
    }
    return str(value);
}

String buildInitFolderName(float geometryDiameter, float referenceDiameter, int reynoldsNumber) {
    String geometryTag = formatDiameterTag(geometryDiameter);
    String referenceTag = formatDiameterTag(referenceDiameter);
    if (abs(geometryDiameter - referenceDiameter) < 1e-6) {
        if (abs(geometryDiameter - 8.0) < 1e-6 && reynoldsNumber == 250) {
            return "init_8_250";
        }
        if (abs(geometryDiameter - 32.0) < 1e-6 && reynoldsNumber == 1000) {
            return "init_32_1000";
        }
        return "init_" + geometryTag;
    }
    return "init_" + geometryTag + "_fd_" + referenceTag;
}

String resolveInitFolderName(String explicitLayoutDir, float geometryDiameter, float referenceDiameter, int reynoldsNumber) {
    if (explicitLayoutDir != null) {
        explicitLayoutDir = trim(explicitLayoutDir);
        if (explicitLayoutDir.length() > 0) {
            return explicitLayoutDir;
        }
    }
    return buildInitFolderName(geometryDiameter, referenceDiameter, reynoldsNumber);
}

void settings() {
    size(640, 256);
}

void setup() {
    try {
        if (args != null && args.length >= 2) {
            int port = int(args[0]);
            boolean includeFlow = args[1].equalsIgnoreCase("true");

            // original:
            // if (args.length >= 3) {
            //     Re = int(args[2]);
            // }
            if (args.length >= 3) {
                Re = int(args[2]);
            }

            // original:
            // no setup(args) support for u_inf
            if (args.length >= 4) {
                uInf = float(args[3]);
            }

            server = StartServer(port, includeFlow);

            println("Server started successfully.");
            println("Port = " + port);
            println("Include flow = " + includeFlow);
            println("Initial Re = " + Re);
            println("Initial u_inf = " + uInf);
            println("Initial flow reference diameter = " + flowReferenceDiameter);
        } else {
            println("Error: Insufficient arguments provided.");
            // original:
            // println("Usage: <port> <includeFlow:true/false> [Re]");
            println("Usage: <port> <includeFlow:true/false> [Re] [u_inf]");
        }
    } catch (Exception ex) {
        println("Error starting server: " + ex);
    }

    // setUpNewSim(EpisodeNum, 0.0f, 0.0f, 1.0f, Re);
}

void draw() {
    NextAction = callActionByRemote();
    nextactionA = NextAction[0];
    nextactionB = NextAction[1];
    nextactionC = NextAction[2];
    act_num += 1;

    test.xi0 = nextactionA;
    test.xi1 = nextactionB;
    test.xi2 = nextactionC;

    test.update2();

    flowVelocityX = test.flow.u.x.a;
    flowVelocityY = test.flow.u.y.a;

    ForceInfo info = test.ellipseForceInfo;
    pos = test.pos;
    vel = test.vel;
    surfacePressures = test.surfacePressures;

    String state_cn = multy_state(pos, vel, surfacePressures, info);

    state.clear();
    state.add(state_cn);

    state_sem.release();
}

// remote call action
float[] callActionByRemote() {
    try {
        action_sem.acquire();
    } catch (Exception ex) {
        System.out.println(ex);
    }
    return action;
}

WebServer StartServer(int port, boolean includeFlow) {
    println(port);
    WebServer server = new WebServer(port);
    server.addHandler("connect", new serverHandler(includeFlow));
    server.start();

    System.out.println("Started server successfully.");
    System.out.println("Accepting requests. (Halt program to stop.)");
    return server;
}

// -------------------------
// server handler
// -------------------------
public class serverHandler {
    private boolean includeFlow;

    public serverHandler(boolean includeFlow) {
        this.includeFlow = includeFlow;
    }

    public String Step(String actionInJson) {
        JSONObject output_object = new JSONObject();
        JSONObject input_object = JSONObject.parseObject(actionInJson);

        action[0] = input_object.getFloat("v1");
        action[1] = input_object.getFloat("v2");
        action[2] = input_object.getFloat("v3");

        action_sem.release();

        try {
            state_sem.acquire();
        } catch (InterruptedException e) {
            println(e);
            println("[Error] state do not refresh");
        }

        output_object.put("state", state);
        output_object.put("Re", Re);
        output_object.put("u_inf", uInf);
        output_object.put("flow_reference_diameter", flowReferenceDiameter);
        output_object.put("agent_major_axis", agentMajorAxis);

        if (includeFlow) {
            output_object.put("flow_u", flowVelocityX);
            output_object.put("flow_v", flowVelocityY);
        }

        return output_object.toJSONString();
    }

    public String query_state() {
        JSONObject output_object = new JSONObject();

        output_object.put("state", state);
        output_object.put("Re", Re);
        output_object.put("u_inf", uInf);
        output_object.put("flow_reference_diameter", flowReferenceDiameter);
        output_object.put("agent_major_axis", agentMajorAxis);
        if (test != null) {
            output_object.put("flow_layout_dir", test.getInitFolderName());
            output_object.put("real_cylinder_count", test.getRealCylinderCount());
        }

        if (includeFlow) {
            output_object.put("flow_u", flowVelocityX);
            output_object.put("flow_v", flowVelocityY);
        }

        return output_object.toJSONString();
    }

    public String reset(String actionInJson) {
        JSONObject input_object = JSONObject.parseObject(actionInJson);
        JSONObject output_object = new JSONObject();

        // -------------------------
        // -------------------------
        action[0] = input_object.getFloat("v1");
        action[1] = input_object.getFloat("v2");
        action[2] = input_object.getFloat("v3");

        // -------------------------
        // -------------------------
        float init_x = input_object.getFloat("init_x");
        float init_y = input_object.getFloat("init_y");
        float flow_init = input_object.getFloat("flow_num");

        Float init_vx = input_object.containsKey("init_vx") ? input_object.getFloat("init_vx") : null;
        Float init_vy = input_object.containsKey("init_vy") ? input_object.getFloat("init_vy") : null;
        Float inputCylinderDiameter = input_object.containsKey("cylinder_diameter") ? input_object.getFloat("cylinder_diameter") : null;
        Float inputFlowReferenceDiameter = input_object.containsKey("flow_reference_diameter") ? input_object.getFloat("flow_reference_diameter") : null;
        Float inputAgentMajorAxis = input_object.containsKey("agent_major_axis") ? input_object.getFloat("agent_major_axis") : null;
        String inputFlowLayoutDir = input_object.containsKey("flow_layout_dir") ? input_object.getString("flow_layout_dir") : null;

        Integer inputRe = input_object.containsKey("Re") ? input_object.getInteger("Re") : null;
        if (inputRe != null) {
            Re = inputRe;
            println("Received new Reynolds number: Re = " + Re);
        } else {
            println("No Re provided in reset(), keep current Re = " + Re);
        }

        // original:
        // no reset(json) support for u_inf
        Float inputUInf = input_object.containsKey("u_inf") ? input_object.getFloat("u_inf") : null;
        if (inputUInf != null) {
            uInf = inputUInf;
            println("Received new inflow speed: u_inf = " + uInf);
        } else {
            println("No u_inf provided in reset(), keep current u_inf = " + uInf);
        }

        if (inputCylinderDiameter != null) {
            cylinderDiameter = inputCylinderDiameter;
            println("Received cylinder diameter: D = " + cylinderDiameter);
        } else {
            println("No cylinder diameter provided in reset(), keep current D = " + cylinderDiameter);
        }

        if (inputFlowReferenceDiameter != null) {
            flowReferenceDiameter = inputFlowReferenceDiameter;
            println("Received flow reference diameter: D_ref = " + flowReferenceDiameter);
        } else {
            println("No flow reference diameter provided in reset(), keep current D_ref = " + flowReferenceDiameter);
        }

        if (inputAgentMajorAxis != null) {
            agentMajorAxis = inputAgentMajorAxis;
            println("Received agent major axis: L_agent = " + agentMajorAxis);
        } else {
            println("No agent major axis provided in reset(), keep current L_agent = " + agentMajorAxis);
        }

        if (inputFlowLayoutDir != null && trim(inputFlowLayoutDir).length() > 0) {
            println("Received explicit flow layout dir: " + inputFlowLayoutDir);
        } else {
            println("No explicit flow layout dir provided in reset(); using geometry-based default.");
        }

        println("Reset_simNum = " + simNum);

        // -------------------------
        // -------------------------
        // original:
        // setUpNewSim(simNum, init_x, init_y, flow_init, Re);
        setUpNewSim(simNum, init_x, init_y, flow_init, Re, uInf, cylinderDiameter, flowReferenceDiameter, agentMajorAxis, inputFlowLayoutDir);

        // -------------------------
        // -------------------------
        if (init_vx != null && init_vy != null && test != null) {
            println("Received initial velocity for ellipse: vx = " + init_vx + ", vy = " + init_vy);
            PVector newVel = new PVector(init_vx, init_vy);
            test.setEllipseVelocity(newVel);
        } else {
            println("No initial velocity provided or test is null.");
        }

        // -------------------------
        // -------------------------
        simNum += 1;

        // -------------------------
        // -------------------------
        action_sem.release();
        println("action released");

        // -------------------------
        // -------------------------
        try {
            state_sem.acquire();
        } catch (InterruptedException e) {
            println("[Error] state do not refresh: " + e);
        }

        // -------------------------
        // -------------------------
        output_object.put("state", state);
        output_object.put("Re", Re);
        output_object.put("u_inf", uInf);
        output_object.put("flow_reference_diameter", flowReferenceDiameter);
        output_object.put("agent_major_axis", agentMajorAxis);
        if (test != null) {
            output_object.put("flow_layout_dir", test.getInitFolderName());
            output_object.put("real_cylinder_count", test.getRealCylinderCount());
        }

        if (includeFlow) {
            output_object.put("flow_u", flowVelocityX);
            output_object.put("flow_v", flowVelocityY);
        }

        println("complete reset");
        return output_object.toJSONString();
    }
}

// -------------------------
// original:
// void setUpNewSim(int runNum, float init_pos_x, float init_pos_y, float init_flow, int inputRe)
// -------------------------
void setUpNewSim(int runNum, float init_pos_x, float init_pos_y, float init_flow, int inputRe, float inputUInf, float inputCylinderDiameter, float inputFlowReferenceDiameter, float inputAgentMajorAxis) {
    setUpNewSim(runNum, init_pos_x, init_pos_y, init_flow, inputRe, inputUInf, inputCylinderDiameter, inputFlowReferenceDiameter, inputAgentMajorAxis, null);
}

void setUpNewSim(int runNum, float init_pos_x, float init_pos_y, float init_flow, int inputRe, float inputUInf, float inputCylinderDiameter, float inputFlowReferenceDiameter, float inputAgentMajorAxis, String inputFlowLayoutDir) {
    int localXLengths = 20;
    int localYLengths = 8;
    int localZoom = 100 / resolution;

    float gR = 3;
    float xi0 = 0, xi1 = 0, xi2 = 0, theta = PI / 6;

    smooth();

    if (localZoom <= 1) {
        localZoom = 1;
    }

    // original:
    // println("Initializing simulation with Re = " + inputRe);
    float effectiveRe = inputFlowReferenceDiameter == 0.0f ? 0.0f : inputRe * inputCylinderDiameter / inputFlowReferenceDiameter;
    String resolvedInitFolderName = resolveInitFolderName(
        inputFlowLayoutDir,
        inputCylinderDiameter,
        inputFlowReferenceDiameter,
        inputRe
    );
    println(
        "Initializing simulation with Re = " + inputRe +
        ", u_inf = " + inputUInf +
        ", cylinder_diameter = " + inputCylinderDiameter +
        ", flow_reference_diameter = " + inputFlowReferenceDiameter +
        ", agent_major_axis = " + inputAgentMajorAxis +
        ", effective_Re = " + effectiveRe +
        ", init_folder = " + resolvedInitFolderName
    );

    // original call:
    // test = new Pinball(
    //     resolution,
    //     inputRe,
    //     gR,
    //     theta,
    //     xi0,
    //     xi1,
    //     xi2,
    //     tStep,
    //     localXLengths,
    //     localYLengths,
    //     true,
    //     init_pos_x,
    //     init_pos_y,
    //     init_flow
    // );
    test = new Pinball(
        resolution,
        inputRe,
        gR,
        theta,
        xi0,
        xi1,
        xi2,
        tStep,
        localXLengths,
        localYLengths,
        true,
        init_pos_x,
        init_pos_y,
        init_flow,
        inputUInf,
        inputCylinderDiameter,
        inputFlowReferenceDiameter,
        inputAgentMajorAxis,
        resolvedInitFolderName
    );

    // Disable the unused scalar log file to avoid creating blank
    // saved/<runNum>.txt files for every simulation run.
    // dat = new SaveScalar(
    //     "saved/" + str(runNum) + ".txt",
    //     (float) resolution,
    //     (float) localXLengths,
    //     (float) localYLengths,
    //     32
    // );

    // The current XML-RPC tasks do not use per-run saved/<runNum>/ directories,
    // so skip creating them to keep the saved folder clean.
    // new File(datapath + str(runNum)).mkdir();

    nextactionA = 0;
    nextactionB = 0;
    nextactionC = 0;
}

void setUpNewSim(int runNum) {
    setUpNewSim(runNum, 0.0f, 0.0f, 1.0f, Re, uInf, cylinderDiameter, flowReferenceDiameter, agentMajorAxis, null);
}

void setUpNewSim(int runNum, float init_pos_x, float init_pos_y, float init_flow) {
    setUpNewSim(runNum, init_pos_x, init_pos_y, init_flow, Re, uInf, cylinderDiameter, flowReferenceDiameter, agentMajorAxis, null);
}

// -------------------------
// -------------------------
public String multy_state(
    PVector pos,
    PVector vel,
    ArrayList<Float> surfacePressures,
    ForceInfo info
) {
    JSONObject multy_state_json = new JSONObject();

    multy_state_json.put("Re", Re);
    multy_state_json.put("u_inf", uInf);
    multy_state_json.put("flow_reference_diameter", flowReferenceDiameter);
    multy_state_json.put("agent_major_axis", agentMajorAxis);

    // kinematics
    multy_state_json.put("vel_x", vel.x);
    multy_state_json.put("vel_y", vel.y);
    multy_state_json.put("vel_angle", vel.z);

    multy_state_json.put("pos_x", pos.x);
    multy_state_json.put("pos_y", pos.y);
    multy_state_json.put("angle", pos.z);

    multy_state_json.put("surfacePressures_1", surfacePressures.get(0));
    multy_state_json.put("surfacePressures_2", surfacePressures.get(1));
    multy_state_json.put("surfacePressures_3", surfacePressures.get(2));
    multy_state_json.put("surfacePressures_4", surfacePressures.get(3));
    multy_state_json.put("surfacePressures_5", surfacePressures.get(4));
    multy_state_json.put("surfacePressures_6", surfacePressures.get(5));
    multy_state_json.put("surfacePressures_7", surfacePressures.get(6));
    multy_state_json.put("surfacePressures_8", surfacePressures.get(7));

    // forces
    if (info != null) {
        // external force
        multy_state_json.put("f_ext_x", info.f_external.x);
        multy_state_json.put("f_ext_y", info.f_external.y);
        multy_state_json.put("m_ext", info.m_external);

        // fluid force
        multy_state_json.put("f_fluid_x", info.f_fluid.x);
        multy_state_json.put("f_fluid_y", info.f_fluid.y);
        multy_state_json.put("m_fluid", info.m_fluid);

        // total force
        multy_state_json.put("f_total_x", info.f_external.x + info.f_fluid.x);
        multy_state_json.put("f_total_y", info.f_external.y + info.f_fluid.y);
        multy_state_json.put("m_total", info.m_external + info.m_fluid);
    }

    return multy_state_json.toJSONString();
}


// import java.util.*;
// import org.apache.xmlrpc.*;
// import java.util.concurrent.*;
// import java.util.concurrent.Semaphore;
// import com.alibaba.fastjson.JSONObject;
// Pinball test;  
// SaveScalar dat;
// SaveData veldata1;
// SaveData veldata2;
// SaveData veldata3;
// SaveVectorField data;
// float maxT;
// PrintWriter output;

// int Re = 500;
// float chord = 1.0;
// int resolution = 16, xLengths = 20, yLengths = 8, zoom = 100/resolution;
// int plotTime = 20;
// int picNum = 20;
// int simNum = 1;
// float tStep = .0075;
// String datapath = "saved" + "/";
// int EpisodeNum = 1;
// int initTime = 1, callLearn = 16, act_num = 0;
// int EpisodeTime = 60, ActionTime = 0; //TODO: actionTime = 5
// float CT = 0, CL = 0, CP = 0, forceX = 0;
// float AvgCT = 0, Avgeta = 0;
// float AoA = 0, A = 0;
// float y = 0, angle = 0;
// PVector pos = new PVector();
// PVector vel = new PVector();
// float cost = 0, ref = 5, ave_reward=0; //
// String p;
// XmlRpcClient client;
// WebServer server;
// ArrayList<PVector> velvalue = new ArrayList<PVector>();
// ArrayList<Float> CV15 = new ArrayList<Float>();
// ArrayList<Float> CV30 = new ArrayList<Float>();
// ArrayList<Float> CV50 = new ArrayList<Float>();
// ArrayList<Float> surfacePressures;
// int velcount = 0;
// float[] ycoords;

// int StepTime = 10, StepCount = 1;// used for adjust Ct avg length
// // flow_info

// float nextactionC=0, nextactionB=0,nextactionA=0,nextactionAvel = 0, nextactionAoAvel = 0;
// float formerA = 0, formerAoA = 0,formerAvel = 0, formerAoAvel = 0;
// float[] NextAction = {nextactionA,nextactionB,nextactionC};
// float[] FormalAction = {formerA,formerAvel,formerAoA, formerAoAvel};

// //remote info exchange
// ArrayList state = new ArrayList();
// float[] action = new float[3];
// float reward_buffer = 0;
// Boolean done = false;
// int reset_flag = 0;
// private float[][] flowVelocityX;
// private float[][] flowVelocityY;
// PVector target = new PVector(150,100);

// // Semaphore to provide asynchronization
// Semaphore action_sem = new Semaphore(0);
// Semaphore state_sem = new Semaphore(0);




// void settings()
// {
//   size(640, 256);

// }

// void setup() {
//     try {
//         if (args != null && args.length > 1) {
//             println("Server started on port: " + port + " with flow flag: " + includeFlow);
//         } else {
//             println("Error: Insufficient arguments provided. Please specify a port and flow flag.");
//         }
//     } catch (Exception ex) {
//         println("Error starting server: " + ex);
//     }
//     // setUpNewSim(EpisodeNum);
// }

// void draw() {
//   NextAction = callActionByRemote();
//   nextactionA = NextAction[0];
//   nextactionB = NextAction[1];
//   nextactionC = NextAction[2];
//   act_num += 1;

//   test.xi0 = nextactionA;
//   test.xi1 = nextactionB;
//   test.xi2 = nextactionC;

//   // （320+2） * （128+2）
//   test.update2();
//   //println("Type of test.flow.u.x.a: " + test.flow.u.x.a.getClass());
//   flowVelocityX = test.flow.u.x.a;
//   flowVelocityY = test.flow.u.y.a;

//   ForceInfo info = test.ellipseForceInfo;
//   pos = test.pos;
//   vel = test.vel;
//   surfacePressures = test.surfacePressures;
//   // String state_cn = multy_state(pos, vel, surfacePressures);
//   String state_cn = multy_state(pos, vel, surfacePressures, info);
//   //println("Lilypad Print:", pos);
  
//   state.clear();
//   state.add(state_cn);
//   // flowVelocityjson = flowFieldToJson(flowVelocity);

//   state_sem.release();
// }


// // remote call action
// float[] callActionByRemote()
// {
//   try
//   {
//     // action_sem will wait, utill the server receive the action
//     action_sem.acquire();
//   }
//   catch (Exception ex)
//   {
//     System.out.println(ex);
//   }
//   return action;
// }


// WebServer StartServer(int port, boolean includeFlow) {
//     println(port);
//     WebServer server = new WebServer(port);
//     server.addHandler("connect", new serverHandler(includeFlow));
//     server.start();

//     System.out.println("Started server successfully.");
//     System.out.println("Accepting requests. (Halt program to stop.)");
//     return server;
// }


// // server handler to provide api
// public class serverHandler {
//     private boolean includeFlow; 

//     public serverHandler(boolean includeFlow) {
//     }

//     public String Step(String actionInJson) {
//         JSONObject output_object = new JSONObject();
//         JSONObject input_object = JSONObject.parseObject(actionInJson);

//         action[0] = input_object.getFloat("v1");
//         action[1] = input_object.getFloat("v2");
//         action[2] = input_object.getFloat("v3");

//         action_sem.release();

//         try {
//             state_sem.acquire();
//         } catch (InterruptedException e) {
//             println(e);
//             println("[Error] state do not refresh");
//         }

//         output_object.put("state", state);
//         if (includeFlow) {
//             output_object.put("flow_u", flowVelocityX);
//             output_object.put("flow_v", flowVelocityY);
//         }
//         return output_object.toJSONString();
//     }

//     public String query_state() {
//         JSONObject output_object = new JSONObject();
//         output_object.put("state", state);
//         if (includeFlow) {
//             output_object.put("flow_u", flowVelocityX);
//             output_object.put("flow_v", flowVelocityY);
//         }
//         return output_object.toJSONString();
//     }

//     public String reset(String actionInJson) {
//         JSONObject input_object = JSONObject.parseObject(actionInJson);
//         JSONObject output_object = new JSONObject();

//         // -------------------------
//         action[0] = input_object.getFloat("v1");
//         action[1] = input_object.getFloat("v2");
//         action[2] = input_object.getFloat("v3");

//         // -------------------------
//         float init_x = input_object.getFloat("init_x");
//         float init_y = input_object.getFloat("init_y");
//         float flow_init = input_object.getFloat("flow_num");

//         Float init_vx = input_object.containsKey("init_vx") ? input_object.getFloat("init_vx") : null;
//         Float init_vy = input_object.containsKey("init_vy") ? input_object.getFloat("init_vy") : null;

//         println("Reset_simNum " + simNum);

//         // -------------------------
//         setUpNewSim(simNum, init_x, init_y, flow_init);

//         // -------------------------
//         if (init_vx != null && init_vy != null && test != null) {
//             println("Received initial velocity for ellipse: vx=" + init_vx + ", vy=" + init_vy);
            
//             PVector newVel = new PVector(init_vx, init_vy);
//         } else {
//             println("No initial velocity provided or test is null.");
//         }

//         // -------------------------
//         simNum += 1;

//         // -------------------------
//         action_sem.release();
//         println("action released");

//         // -------------------------
//         try {
//             state_sem.acquire();
//         } catch (InterruptedException e) {
//             println("[Error] state do not refresh: " + e);
//         }

//         // -------------------------
//         output_object.put("state", state);
//         if (includeFlow) {
//             output_object.put("flow_u", flowVelocityX);
//             output_object.put("flow_v", flowVelocityY);
//         }

//         println("complete reset");
//         return output_object.toJSONString();
//     }
// }


// void setUpNewSim(int runNum, float init_pos_x, float init_pos_y, float init_flow) {       
//   int xLengths = 20, yLengths = 8, zoom = 100 / resolution, Re = 500;    
//   float gR = 3;        
//   float xi0 = 0, xi1 = 0, xi2 = 0, theta = PI / 6;  

//   smooth();

//   if (zoom <= 1) { zoom = 1; }

//   test = new Pinball(resolution, Re, gR, theta, xi0, xi1, xi2, tStep, xLengths, yLengths, true, init_pos_x, init_pos_y, init_flow);

//   // test = new Pinball(resolution, Re, gR, theta, xi0, xi1, xi2, tStep, xLengths, yLengths, false, init_pos_x, init_pos_y);

//   dat = new SaveScalar("saved/" + str(runNum) + ".txt", (float) resolution, (float) xLengths, (float) yLengths, 32);

//   new File(datapath + str(runNum)).mkdir();
//   nextactionA = 0;
//   nextactionB = 0;
//   nextactionC = 0;
// }


// void setUpNewSim(int runNum) {       
//   // setUpNewSim(runNum, 0.0f, 0.0f, 1.0f, null, null);
//   setUpNewSim(runNum, 0.0f, 0.0f, 1.0f);
// }

// public String multy_state(
//     PVector pos,
//     PVector vel,
//     ArrayList<Float> surfacePressures,
//     ForceInfo info
// ) {
//     JSONObject multy_state_json = new JSONObject();

//     // -----------------
//     // kinematics
//     multy_state_json.put("vel_x", vel.x);
//     multy_state_json.put("vel_y", vel.y);
//     multy_state_json.put("vel_angle", vel.z);

//     multy_state_json.put("pos_x", pos.x);
//     multy_state_json.put("pos_y", pos.y);
//     multy_state_json.put("angle", pos.z);

//     multy_state_json.put("surfacePressures_1", surfacePressures.get(0));
//     multy_state_json.put("surfacePressures_2", surfacePressures.get(1));
//     multy_state_json.put("surfacePressures_3", surfacePressures.get(2));
//     multy_state_json.put("surfacePressures_4", surfacePressures.get(3));
//     multy_state_json.put("surfacePressures_5", surfacePressures.get(4));
//     multy_state_json.put("surfacePressures_6", surfacePressures.get(5));
//     multy_state_json.put("surfacePressures_7", surfacePressures.get(6));
//     multy_state_json.put("surfacePressures_8", surfacePressures.get(7));

//     // -----------------
//     if (info != null) {
//         // println("info.f_external.x = " + info.f_external.x);
//         // println("info.f_external.y = " + info.f_external.y);
//         // println("info.m_external = " + info.m_external);
//         // external force
//         multy_state_json.put("f_ext_x", info.f_external.x);
//         multy_state_json.put("f_ext_y", info.f_external.y);
//         multy_state_json.put("m_ext", info.m_external);

//         // fluid force
//         multy_state_json.put("f_fluid_x", info.f_fluid.x);
//         multy_state_json.put("f_fluid_y", info.f_fluid.y);
//         multy_state_json.put("m_fluid", info.m_fluid);

//         // total force
//         multy_state_json.put("f_total_x", info.f_external.x + info.f_fluid.x);
//         multy_state_json.put("f_total_y", info.f_external.y + info.f_fluid.y);
//         multy_state_json.put("m_total", info.m_external + info.m_fluid);
//     }

//     return multy_state_json.toJSONString();
// }


// // public String multy_state(PVector pos, PVector vel, ArrayList<Float> surfacePressures) {
// //   JSONObject multy_state_json = new JSONObject();
// //   multy_state_json.put("vel_x", vel.x);
// //   multy_state_json.put("vel_y", vel.y);
// //   multy_state_json.put("vel_angle", vel.z);
// //   multy_state_json.put("pos_x", pos.x);
// //   multy_state_json.put("pos_y", pos.y);
// //   multy_state_json.put("angle", pos.z);
// //   multy_state_json.put("surfacePressures_1", surfacePressures.get(0));
// //   multy_state_json.put("surfacePressures_2", surfacePressures.get(1));
// //   multy_state_json.put("surfacePressures_3", surfacePressures.get(2));
// //   multy_state_json.put("surfacePressures_4", surfacePressures.get(3));
// //   multy_state_json.put("surfacePressures_5", surfacePressures.get(4));
// //   multy_state_json.put("surfacePressures_6", surfacePressures.get(5));
// //   multy_state_json.put("surfacePressures_7", surfacePressures.get(6));
// //   multy_state_json.put("surfacePressures_8", surfacePressures.get(7));
// //  return multy_state_json.toJSONString();
// // }
