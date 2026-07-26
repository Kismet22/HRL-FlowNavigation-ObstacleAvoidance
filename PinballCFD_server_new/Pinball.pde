class Pinball {
  BDIM flow;
  BodyUnion body;
  EllipseBody ellipse;
  boolean QUICK = true, order2 = true;
  int n, m, out, up, resolution, NT = 1;
  float dt, t, D, xi0, xi1, xi2, theta;
  float xi0_m, xi1_m, xi2_m, gR, theta_m, r, dphi0, dphi1, dphi2;
  float pos_x_default, pos_y_default;
  float uInf;
  float flowReferenceDiameter;
  float agentMajorAxis;
  String initFolderName;
  ArrayList<PVector> circleCenters;
  int realCylinderCount;
  FloodPlot flood;
  PVector force, force_0, force_1, force_2;
  PVector vel, pos;
  ArrayList<Float> surfacePressures;
  ForceInfo ellipseForceInfo;
  float x1, y1, x2, y2, x3, y3;

  // original:
  // Pinball(int resolution, int Re, float gR, float theta, float xi0, float xi1, float xi2,
  //         float dtReal, int xLengths, int yLengths, boolean isResume,
  //         float _pos_x, float _pos_y, float simNum)
  Pinball(int resolution, int Re, float gR, float theta, float xi0, float xi1, float xi2,
          float dtReal, int xLengths, int yLengths, boolean isResume,
          float _pos_x, float _pos_y, float simNum, float inputUInf, float cylinderDiameter, float inputFlowReferenceDiameter, float inputAgentMajorAxis, String inputInitFolderName) {

    n = xLengths * resolution;
    m = yLengths * resolution;

    pos_x_default = (_pos_x != 0.0f || _pos_y != 0.0f) ? _pos_x : 6 * n / 8;
    pos_y_default = (_pos_x != 0.0f || _pos_y != 0.0f) ? _pos_y : m / 2;

    this.resolution = resolution;
    this.xi0 = xi0;
    this.xi1 = xi1;
    this.xi2 = xi2;
    this.gR = gR;
    this.theta = theta;
    this.dt = dtReal * this.resolution;
    this.uInf = inputUInf;
    this.flowReferenceDiameter = inputFlowReferenceDiameter;
    this.agentMajorAxis = inputAgentMajorAxis;
    this.initFolderName = inputInitFolderName;
    theta_m = theta;

    Window view = new Window(0, 0, n, m);
    D = cylinderDiameter;
    float ellipseHeight = this.agentMajorAxis;

    float r = D + gR * D;
    int simNumInt = (int) simNum;

    circleCenters = new ArrayList<PVector>();
    if (isResume) {
      circleCenters = loadCylinderCenters(
        "saved/" + initFolderName + "/init_" + str(simNumInt) + ".txt"
      );
    } else {
      circleCenters = buildDefaultCylinderCenters(r);
    }

    realCylinderCount = circleCenters.size();
    if (realCylinderCount < 3) {
      throw new RuntimeException(
        "Expected at least 3 real cylinders in layout " + initFolderName +
        ", got " + realCylinderCount
      );
    }
    x1 = circleCenters.get(0).x;
    y1 = circleCenters.get(0).y;
    x2 = circleCenters.get(1).x;
    y2 = circleCenters.get(1).y;
    x3 = circleCenters.get(2).x;
    y3 = circleCenters.get(2).y;
    println("Loaded " + realCylinderCount + " real cylinders from layout: " + initFolderName);

    ellipse = new EllipseBody(pos_x_default, pos_y_default, ellipseHeight, 1.5, view);

    body = new BodyUnion(pos_x_default, pos_y_default, view);
    for (PVector center : circleCenters) {
      body.add(new CircleBody(center.x, center.y, D, view));
    }
    body.add(ellipse);

    // original:
    // flow = new BDIM(n, m, dt, body, (float) D / Re, QUICK);
    flow = new BDIM(n, m, dt, body, (float) this.flowReferenceDiameter / Re, QUICK, uInf);

    if (isResume) {
      flow.resume("saved/" + initFolderName + "/init_" + str(simNumInt) + ".bdim");
      // original:
      // no additional inflow rescaling after resume
      flow.rescaleState(uInf);
    }

    flood = new FloodPlot(view);
    flood.range = new Scale(-1, 1);
    flood.setLegend("vorticity");

    force_0 = new PVector();
  }

  // ----------------------------
  void setEllipseVelocity(PVector vel) {
      if (ellipse != null) {
          println("Setting ellipse velocity to: " + vel);
          ellipse.setVelocity(vel);
      } else {
          println("Ellipse is null, cannot set velocity!");
      }
  }

  // ----------------------------
  void update2() {
    flow.dt = dt;
    force_0.x = xi0;
    force_0.y = xi1;
    dphi0 = xi2; // torque

    // body.bodyList.get(3).react(flow, force_0, dphi0);
    ellipseForceInfo = ellipse.react_1(flow, force_0, dphi0);


    flow.update(body);
    if (order2) {
      flow.update2(body);
    }

    t += dt / resolution;

    vel = ellipse.dotxc.copy();
    vel.z = ellipse.dotphi;
    pos = ellipse.xc.copy();
    pos.z = ellipse.phi;

    surfacePressures = ellipse.calculateSurfacePressures(flow.p);
  }

  // ----------------------------
  void display() {
    flood.display(flow.u.curl());
    body.display();
    flood.displayTime(t);
  }

  ArrayList<PVector> buildDefaultCylinderCenters(float spacingRadius) {
    ArrayList<PVector> centers = new ArrayList<PVector>();
    centers.add(new PVector(n / 6, m / 2 + spacingRadius / 2));
    centers.add(new PVector(n / 6, m / 2 - spacingRadius / 2));
    centers.add(new PVector(n / 6 + spacingRadius * cos(theta), m / 2));
    return centers;
  }

  ArrayList<PVector> loadCylinderCenters(String layoutPath) {
    ArrayList<PVector> centers = new ArrayList<PVector>();
    String[] lines = loadStrings(layoutPath);
    if (lines == null) {
      throw new RuntimeException("Failed to load cylinder layout file: " + layoutPath);
    }
    if (lines.length < 6 || lines.length % 2 != 0) {
      throw new RuntimeException(
        "Cylinder layout file must contain an even number of coordinates for at least 3 cylinders: " +
        layoutPath + " (" + lines.length + " lines)"
      );
    }

    for (int i = 0; i < lines.length; i += 2) {
      float cx = float(trim(lines[i]));
      float cy = float(trim(lines[i + 1]));
      centers.add(new PVector(cx, cy));
    }

    return centers;
  }

  int getRealCylinderCount() {
    return realCylinderCount;
  }

  String getInitFolderName() {
    return initFolderName;
  }
}



// class Pinball {
//   BDIM flow;
//   BodyUnion body;
//   boolean QUICK = true, order2 = true;
//   int n, m, out, up, resolution,NT=1;
//   float dt, t, D, xi0, xi1, xi2,theta;
//   float xi0_m, xi1_m, xi2_m, gR, theta_m, r, dphi0, dphi1, dphi2;
//   float pos_x_default, pos_y_default;
//   FloodPlot flood;
//   PVector force, force_0, force_1, force_2;
//   PVector vel, pos;
//   ArrayList<Float> surfacePressures;

//   //Pinball (int resolution, int Re,  float gR,  float theta,  float xi0,  float xi1,  float xi2, float dtReal, int xLengths, int yLengths, boolean isResume, float _pos_x, float _pos_y, float simNum, Float initVx, Float initVy) {
//   Pinball (int resolution, int Re,  float gR,  float theta,  float xi0,  float xi1,  float xi2, float dtReal, int xLengths, int yLengths, boolean isResume, float _pos_x, float _pos_y, float simNum) {
//     n = xLengths*resolution;
//     m = yLengths*resolution;

//     // float vx = (initVx != null) ? initVx : 0.0;
//     // float vy = (initVy != null) ? initVy : 0.0;
//     // PVector initVel = new PVector(vx, vy);

//     if (_pos_x != 0.0f || _pos_y != 0.0f) {
//         pos_x_default = _pos_x;
//         pos_y_default = _pos_y;
//     } else {
//         pos_x_default = 6 * n / 8;  
//         pos_y_default = m / 2;  
//     }

//     this.resolution = resolution;
//     this.xi0 = xi0;
//     this.xi1 = xi1;
//     this.xi2 = xi2;
//     this.gR = gR;
//     this.theta = theta;
//     this.dt = dtReal*this.resolution;
//     theta_m=theta;

//     Window view = new Window(0, 0, n, m); // zoom the display around the body
//     D=resolution;

//     float r=D+gR*D;
//     int simNumInt = (int)simNum;

    
//     if (isResume) {
//       String[] lines = loadStrings("saved/init_16/init_" + str(simNumInt) + ".txt");
//       x1 = float(lines[0]);
//       y1 = float(lines[1]);
//       x2 = float(lines[2]);
//       y2 = float(lines[3]);
//       x3 = float(lines[4]);
//       y3 = float(lines[5]);
//     } 

//     // println(x1, y1, x2, y2, x3, y3);

//     // body = new BodyUnion(
//     //     new CircleBody(x1, y1, D, view),
//     //     new CircleBody(x2, y2, D, view),
//     //     new CircleBody(x3, y3, D, view),
//     //     new EllipseBody(pos_x_default, pos_y_default, D/2, 1.5, view, initVel)
//     // );

//     EllipseBody ellipse = new EllipseBody(pos_x_default, pos_y_default, D/2, 1.5, view);

//     body = new BodyUnion(
//         new CircleBody(x1, y1, D, view),
//         new CircleBody(x2, y2, D, view),
//         new CircleBody(x3, y3, D, view),
//         ellipse
//     );

//     // body =new BodyUnion(new CircleBody(n/6, m/2+r/2, D, view),
//     // new CircleBody(n/6, m/2-r/2, D, view),
//     // new CircleBody(n/6+r*cos(theta), m/2, D, view),
//     // new EllipseBody(pos_x_default, pos_y_default, D/2, 1.5, view));
//     flow = new BDIM(n,m,dt,body,(float)D/Re,QUICK);
    
//     // if(isResume){
//     //   // flow.resume("saved_1/init/init.bdim");// initial state with swimmer
//     //   flow.resume("saved_1/init/init_1.bdim");// initial state without swimmer
//     // }

//     if(isResume){
//       flow.resume("saved/init_16/init_" + str(simNumInt) + ".bdim");
//     }
    
//     flood = new FloodPlot(view);
//     flood.range = new Scale(-1, 1);
//     flood.setLegend("vorticity"); 


//     void setEllipseVelocity(PVector vel) {
//         if (body != null && body.bodyList.size() > 0) {
//             Body ellipseBody = body.bodyList.get(body.bodyList.size() - 1);
//             ellipseBody.setVelocity(vel);
//         }
//     }
//   }


// void update2(){
//   //dt = flow.checkCFL();
//   flow.dt = dt;
//   force_0.x = xi0;
//   force_0.y = xi1;

//   // body.bodyList.get(3).react(flow);
//   body.bodyList.get(3).react(flow,force_0,dphi0);
              
//   flow.update(body);
//   if (order2) {flow.update2(body);}

//   t += dt/resolution;  //nonedimension
  
//   vel = body.bodyList.get(3).dotxc;
//   vel.z = body.bodyList.get(3).dotphi;
//   pos = body.bodyList.get(3).xc;
//   pos.z = body.bodyList.get(3).phi;
//   surfacePressures = body.bodyList.get(3).calculateSurfacePressures(flow.p);

//   //println("Flow velocity at target [88][64]: " + flow.u.x.a[88][64] + ", " + flow.u.y.a[88][64]);
//  }

//   void display() {
//     flood.display(flow.u.curl());
//     body.display();
//     flood.displayTime(t);
//   }
// }
