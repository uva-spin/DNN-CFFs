import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

class JI21():

    def __init__(self, k, Q2, x, t, phi, alpha=0, beta=0, twist=3, FF_param='kelly'):
        '''
        Args:
            kins(sequence of floats): Kinematic variables k, Q², x_b, t where
                - k (float)  : incoming lepton energy in the target rest frame(GeV)
                - Q2 (float): Photon virtuality (GeV^2)
                - x (float): Bjorken scaling variable
                - t (float): Momentum transfer squared (GeV^2)
                - alpha (float): alpha light cone parameter in Guo 2021
                - beta (float): beta light cone parameter in Guo 2021
                - twist (int): 2 for pure twist-2, otherwise include all kinematic orders with twist-2 CFFs
                - FF_param (string): type of parameterisation to use for form factors. Default is kelly
        '''

        self.PI = 3.141592653589793
        self.ALPHA = 1/137.0359998
        self.M2 = 0.93827208816*0.93827208816
        self.GeV_to_nb = 0.389379e6

        self.CFF_NAMES = ["ReH","ReHt","ReE","ReEt","ImH","ImHt","ImE","ImEt"]

        self.k = k
        self.Q2 = Q2
        self.x = x
        self.t = t
        self.phi = phi

        # BKM 2010 : Eq (1.2)
        self.e2 = 4.*x*x*self.M2/Q2
        e2 = self.e2

        self.g2 = 4.*self.M2*x*x/Q2

        Q = jnp.sqrt(self.Q2)
        g = jnp.sqrt(self.g2)
        M = 0.93827208816

        # Definition of lepton energy loss. Maybe from DIS theory?
        self.y = jnp.sqrt(Q2/e2)/k
        y = self.y

        self.F1, self.F2 = self.form_factors(t, param=FF_param)
        # self.P1, self.P2 = self.compute_P1_P2()

        # Guo 2021: prefactor in front of Eq (2.3) with phi_s integrated (valid for everything but T polarised target)
        self.GAMMA = self.GeV_to_nb*self.ALPHA**3 *x*y*y/(8.*self.PI*Q2*Q2*jnp.sqrt(1.+self.g2))

        g2 = self.g2
        M2 = self.M2

        # ============== 4-vector scalar products ==============

        q2 = -Q2
        qqp = -0.5*(Q2+t)
        kq = -0.5*Q2
        Pq = Q2/(2.*x)
        Ppq = Pq+0.5*(-Q2+t)
        Pqp = Pq+0.5*t
        Ppqp = Pq-0.5*Q2
        kP = jnp.sqrt(Q2*M2/g2)/y
        kpP = Q2*(1.-y)/(2.*x*y)

        kpPp = (-4*M2*Q*(-1 + y)*g*(1 + g2) + 2*Q*t*(-1 + y)*g*(1 + g2) + M*(-2*t*x + (Q2 - t)*g2)*(-2 + y*(2 + g2)) + M*g2*jnp.sqrt(4*t*(-1 + x)*(Q2 + t*x) - (Q2 + t)**2*g2)*jnp.sqrt(4 - y*(4 + y*g2))*jnp.cos(phi))/(4.*M*y*g2*(1 + g2))

        kpqp = 0.5*Q2+kpP-kpPp
        kqp = kpqp+qqp
        kPp = kpPp+Pq+0.5*(t-Q2)

        eps_k_p_q_qp = -0.5*(M*Q*(Q2 + t*x)*jnp.sqrt(1-(1+((Q2+t)*g2)/(2.*(Q2 + t*x)))**2/(1 + g2))*
                        jnp.sqrt(4 - y*(4 + y*g2))*jnp.sin(phi))/(y*g2)
        
        if alpha==0:

            # Guo 2021: Eq (3.11)
            self.xi = x * (1.+t/Q2)/(2.-x*(1.-t/Q2))
            xi = self.xi

            Pbarqp = 0.5*(Pqp+Ppqp)

            eta = xi
            nqp = 0
            nk = kqp/Pbarqp
            nq = -2.*xi

            eps_k_n_q_qp = 0.
            eps_k_n_p_pp = eps_k_p_q_qp/Pbarqp
        
        else:

            # Guo 2021: Eq (3.11)
            self.xi = x/(2-x) - 2*x*(2*alpha*M2*x**2 + (x-1)*(1-2*alpha+(beta-1)*x)*t)/((x-2)**2*(1+(beta-1)*x)*Q2)
            xi = self.xi
            
            DP2 = (-4*M2*xi**2 + t*(-1 + xi**2))/(1 + (-1 + 2*beta)*xi)**2
            eta = ((-Q2 + t + 2*DP2 - 2*alpha*DP2 + jnp.sqrt((Q2 + t)**2 + 4*alpha*(Q2 + t - t*alpha)*DP2))*xi)/(2.*(t + DP2))

            a = 1 - xi + 2*beta*xi
            b = (M2 + beta**2*DP2)/(2.*(1 - xi)) + (beta*(t + DP2))/(4.*xi)
            c = -2*(eta - xi) - 2*alpha*xi
            d = -0.25*(-Q2 + (-1 + alpha)**2*DP2)/eta + ((1 - alpha)*(t + DP2))/(4.*xi)

            nqp = (-2*c*M*t*x*(Q2 + t*x)*(-1 + beta) + c*Q*(Q2 + t*x)*(2*M2 + t*(-1 + beta))*g + M*Q2*(Q2 + t)*(a*alpha + \
                            c*(-1 + beta))*g2)/(2.*(b*c - a*d)*M*Q2*g2)

            nk = (c*(4*M2*Q*g*(1 + g2) + 2*Q*t*(-1 + beta)*g*(1 + g2) - \
                M*(-1 + beta)*(2*t*x + (-Q2 + t)*g2)*(2 + y*g2)) + a*M*g2*(-(t*(-1 + alpha)*(2 + 2*x*(-2 + y) + y*g2)) + \
                Q2*(2*(-1 + y + alpha) + y*(1 + alpha)*g2)) + \
                M*(a + c - a*alpha - c*beta)*g2*jnp.sqrt(4*t*(-1 + x)*(Q2 + t*x) - \
                (Q2 + t)**2*g2)*jnp.sqrt(4 - y*(4 + y*g2))*jnp.cos(phi))/(4.*(b*c - a*d)*M*y*g2*(1 + g2))


            nq = (a*M*(t - t*alpha + Q2*(1 + alpha))*g2 + c*(2*M2*Q*g + Q*t*(-1 + beta)*g + \
                    M*(-1 + beta)*(-2*t*x + (Q2 - t)*g2)))/(2.*(b*c - a*d)*M*g2)

            eps_k_n_q_qp = -0.25*(c*(Q2 + t*x)*(-2*M*t*x*(-1 + beta) + 2*M**2*Q*g + Q*t*(-1 + beta)*g)*jnp.sqrt(1 - (1 + ((Q2 + t)*g2)/(2.*(Q2 + t*x)))**2/(1 + g2))*jnp.sqrt(4 - y*(4 + y*g2))*jnp.sin(phi))/((b*c - a*d)*M*y*g**3)
            
            eps_k_n_p_pp = (a*M*Q*(Q2 + t*x)*jnp.sqrt(1 - (1 + ((Q2 + t)*g2)/(2.*(Q2 + t*x)))**2/(1 + g2))*
                            jnp.sqrt(4 - y*(4 + y*g2))*jnp.sin(phi))/(2.*(b*c - a*d)*y*g2)

        # ============== BH Scalars ==============

        # Delta is Pp-P and P in Kriesten 2020 is Pbar in Guo 2021

        tau = -t/(4*self.M2)
        kPbar  = 0.5*(kP  + kPp)  
        kpPbar = 0.5*(kpP + kpPp) 
        kD  = kPp  - kP           
        kpD = kpPp - kpP          

        self.FBHUU = (8*self.M2/(t*kqp*kpqp)) * (2*tau*(self.F1+self.F2)**2*(kD**2 + kpD**2) + \
                (self.F1**2 + tau*self.F2**2)*(4*tau*(kPbar**2 + kpPbar**2) - (tau+1)*(kD**2 + kpD**2)))

        # ============== DVCS Scalars ==============

        if twist==2:
            self.hU = (2-2*y+y**2)/(2*y**2)
        else:
            self.hU = -kq - (kqp**2*q2)/qqp**2 + (2*kq*kqp)/qqp
                
        self.hminusL = kq - (kqp*q2)/qqp

        # ============== Interference Scalars ==============

        self.AIU = (8*(4*kP*kq*kqp**2 - 2*kq*kqp**2*Pq + 2*kqp**3*Pq + 2*kq**2*kqp*Pqp - 4*kP*kq*kqp*qqp - 2*kP*kqp**2 *
               qqp + kq*kqp*Pq*qqp - 2*kqp**2*Pq*qqp - kq**2*Pqp*qqp + kP*kq*qqp**2 + 2*kP*kqp*qqp**2))/(kqp*(kqp - qqp)*qqp)

        self.BIU = (2*(4*kq*kqp**2*nk - 2*kq*kqp**2*nq + 2*kqp**3*nq + 2*kq**2*kqp*nqp - 4*kq*kqp*nk*qqp - 2*kqp**2*nk*qqp + kq*kqp*nq*qqp - 2*kqp**2*nq*qqp - kq**2*nqp*qqp + kq*nk*qqp**2 + 2*kqp*nk*qqp**2)*t)/(kqp*(kqp - qqp)*qqp)

        self.CIU = (-4*(-(kP*nqp*Ppq) + kP*nq*Ppqp + kPp*nqp*Pq - nk*Ppqp*Pq - kPp *
                    nq*Pqp + nk*Ppq*Pqp)*(2*kqp**2 + kq*qqp - 2*kqp*qqp))/(kqp*(kqp - qqp)*qqp)
        
        self.AtIU = (8*(2*kqp**2 + kq*qqp - 2*kqp*qqp)*eps_k_p_q_qp)/(kqp*(kqp - qqp)*qqp)
        
        self.BtIU = (2*(2*kqp**2 + kq*qqp - 2*kqp*qqp)*t*eps_k_n_q_qp)/(kqp*(kqp - qqp)*qqp)
        
        self.CtIU = (-4*(-4*kq*kqp**2 + 4*kq*kqp*qqp + 2*kqp**2*qqp - kq*qqp**2 - 2*kqp*qqp**2)*
                     eps_k_n_p_pp)/(kqp*(kqp - qqp)*qqp)

        self.AIL = (-8*(kqp*q2 - kq*qqp)*eps_k_p_q_qp)/(kqp*(kqp - qqp)*qqp)

        self.BIL = (-2*(kqp*q2 - kq*qqp)*t*eps_k_n_q_qp)/(kqp*(kqp - qqp)*qqp)

        self.CIL = (4*kq*(2*kqp - qqp)*eps_k_n_p_pp)/(kqp*(kqp - qqp))

        self.AtIL = (8*kq*(2*kqp**2*Pqp + 2*kP*kqp*qqp - kqp*Pq*qqp +
                     kq*Pqp*qqp - 2*kqp*Pqp*qqp - kP*qqp**2))/(kqp*(kqp - qqp)*qqp)

        self.BtIL = (2*kq*(2*kqp**2*nqp + 2*kqp*nk*qqp - kqp*nq*qqp +
                     kq*nqp*qqp - 2*kqp*nqp*qqp - nk*qqp**2)*t)/(kqp*(kqp - qqp)*qqp)

        self.CtIL = (4*kq*(-(kP*nqp*Ppq) + kP*nq*Ppqp + kPp*nqp*Pq - nk*Ppqp *
                     Pq - kPp*nq*Pqp + nk*Ppq*Pqp)*(2*kqp - qqp))/(kqp*(kqp - qqp)*qqp)

    
    def compute_P1_P2(self):
            """
            Returns P1*P2, where P1 and P2 are the dimensional lepton propagators defined in Eq. (2.20).
            """
    
            x, Q2, t, y, g2 = self.x, self.Q2, self.t, self.y, self.g2
            M = 0.93827208816

            pref = jnp.sqrt(Q2*g2)/(4.*M*x*y*(1.+g2))
            B = jnp.sqrt(((-4.*t)*(x-1.)*(Q2+t*x)+g2*(Q2+t)**2)*(-4.+y*(4.+y*g2)))

            P1 = pref*(2.*(t+t*x*(y-2.)+Q2*(y-1.))+(Q2+t)*y*g2 + B*jnp.cos(self.phi))/Q2
            P2 = pref*(2.*(Q2+t*(2.*x+y-x*y-1.))+(Q2+t)*y*g2 - B*jnp.cos(self.phi))/Q2
                                                      
            return P1, P2 


    def calculate_cross_sections(self, cffs):
        """
        Calculates the cross sections
        """
        
        BH_UU = self.FBHUU*self.GAMMA/self.t
        
        DVCS_UU = self.compute_DVCS_amplitude(cffs)
        I_E, I_O = self.compute_I_amplitude(cffs)

        XS = BH_UU + I_E + DVCS_UU
        DXS = I_O # (I_LU_p-I_LU_m)/2

        return XS, DXS

    def calculate_BH_DVCS_I(self, cffs):
            """
            Calculates intermediate amplitudes of BH, DVCS and Interference which contribute to the cross section
            """
            
            BH_UU = self.FBHUU*self.GAMMA/self.t
            
            DVCS_UU = self.compute_DVCS_amplitude(cffs)
            I_E, I_O = self.compute_I_amplitude(cffs)
    
            return BH_UU, DVCS_UU, I_E, I_O


    def compute_DVCS_amplitude(self, cffs):

        # h = +/- 1
        # Ll = +/- 1

        FDUU, FDLL = self.compute_DVCS_struct_funcs(cffs)
        
        D_UU = self.GAMMA*FDUU/self.Q2**2
        
        # D_LL = self.GAMMA*h*Ll*FDLL/self.Q2**2

        return D_UU

    def compute_I_amplitude(self, cffs):

        el = 1 # for electron 
        # h = +/- 1
        # Ll = +/- 1

        FIUU, FILU, FIUL, FILL = self.compute_I_struct_funcs(cffs)

        I_UU = -el*self.GAMMA*FIUU/(self.Q2*self.t)
        
        I_LU_p = -el*self.GAMMA*FILU/(self.Q2*self.t)
        # I_LU_m = -I_LU_p

        # I_UL = -el*self.GAMMA*Ll*FIUL/(self.Q2*self.t)
        # I_LL = -el*self.GAMMA*h*Ll*FILL/(self.Q2*self.t)

        return I_UU, I_LU_p

    
    def compute_DVCS_struct_funcs(self, cffs):
        """
        Computes the DVCS structure functions
        """

        ReH, ReHt, ReE, ReEt, ImH, ImHt, ImE, ImEt = cffs

        t, xi = self.t, self.xi

        FDUU = 4*self.hU*((1.-xi**2)*(ReH**2+ImH**2+ReHt**2+ImHt**2)-t*(ReE**2+ImE**2 + xi**2*(ReEt**2+ImEt**2))/(4.*self.M2)-
                 xi**2*(ReE**2+ImE**2 + 2*ReE*ReH+2*ImE*ImH + 2*ReEt*ReHt+2*ImEt*ImHt))

        FDUL = 0.

        FDLL = 8*self.hminusL*( (1-xi**2)*(ReHt*ReH+ImHt*ImH) -xi**2*(ReHt*ReE+ImHt*ImE+ReEt*ReH+ImEt*ImH) -
                              (xi**2/(1+xi) + t/(4*self.M2))*xi*(ReEt*ReE+ImEt*ImE) )

        return FDUU, FDLL


    def compute_I_struct_funcs(self, cffs):
        """
        Computes the Interference structure functions
        """  

        ReH, ReHt, ReE, ReEt, ImH, ImHt, ImE, ImEt = cffs

        t, xi = self.t, self.xi

        FIUU = self.AIU*(self.F1*ReH-t*self.F2*ReE/(4*self.M2)) + self.BIU*(self.F1+self.F2)*(ReH+ReE) +\
            self.CIU*(self.F1+self.F2)*ReHt

        FILU = self.AIL*(self.F1*ImH-t*self.F2*ImE/(4*self.M2)) + self.BIL*(self.F1+self.F2)*(ImH+ImE) +\
            self.CIL*(self.F1+self.F2)*ImHt

        FIUL = self.AtIU*(self.F1*(ImHt-xi**2*ImEt/(1+xi))-self.F2*t*xi*ImEt/(4*self.M2)) + self.BtIU*(self.F1+self.F2)*\
            (ImHt+xi*ImEt/(1+xi)) - self.CtIU*(self.F1+self.F2)*(ImH+xi*ImE/(1+xi))

        FILL = -self.AtIL*(self.F1*(ReHt-xi**2*ReEt/(1+xi))-self.F2*t*xi*ReEt/(4*self.M2)) - self.BtIL*(self.F1+self.F2)*\
            (ReHt+xi*ReEt/(1+xi)) + self.CtIL*(self.F1+self.F2)*(ReH+xi*ReE/(1+xi))

        return FIUU, FILU, FIUL, FILL


    def form_factors(self, t, param='kelly'):
        """
        Computes the Dirac (F1) and Pauli (F2) proton form factors using the dipole approximation for Sachs form factors (dimensionless).

        Parameters:
            t (float): Momentum transfer squared (GeV^2)

        Returns:
            tuple: (F1, F2)
                F1 (float): Dirac form factor
                F2 (float): Pauli form factor
        """

        GM0 = 2.792847337  # Proton magnetic moment

        # Kelly's parametrization fit Parameters 
        # https://journals.aps.org/prc/pdf/10.1103/PhysRevC.70.068202
        # in that paper, GE and GM are functions of Q^2. But Q^2 there is the nucleon momentum transfer, which is equal to -t in the DVCS process.

        a1_GEp = -0.24
        b1_GEp = 10.98
        b2_GEp = 12.82
        b3_GEp = 21.97
        a1_GMp = 0.12
        b1_GMp = 10.97
        b2_GMp = 18.86
        b3_GMp = 6.55

        tau = - 0.25*t/self.M2

        if param=='kelly':
            GEp = (1.+a1_GEp*tau)/(1.+b1_GEp*tau+b2_GEp*tau*tau+b3_GEp*tau*tau*tau)
            GMp = GM0*(1.+a1_GMp*tau)/(1.+b1_GMp*tau +
                                    b2_GMp*tau*tau+b3_GMp*tau*tau*tau)
        else:
            GEp=1/(1-t/0.71)**2
            GMp=2.79*GEp

        F2 = (GMp-GEp)/(1.+tau)  # Pauli FF
        F1 = GMp-F2  # Dirac FF

        return F1, F2