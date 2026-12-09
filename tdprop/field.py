import numpy as np
import math
from tPW.constants import LSPEED, NM2BOHR, FS2AU, PERMITVY, VPM2AU


EXT_FIELD = '.las'

class field_cos2:

    #===========================================================
    def __init__(self, wlen, ins, dur, cep, dly=0.5):
        '''
        wlen :
          Wavelength in nanometers of the carrier oscillations.
        ins :
          Peak intensity in TW/cm^2.
        dur :
          FWHM duration of the vector potential (not intensity) in femtoseconds.
        cep :
          Carrier envelope phase in radians. When cep=0, the peak of the envelope
          coincides with one of the peaks of the carrier oscillations.
        dly :
          Delay of the peak of the envlope in units of the total duration of this
          envelope. Here, total duration refers to the interval of time when the
          laser is on, it is always larger than and thus is not the same as dur.
          For example, 0.5 means that the laser is on immediately after the
          propagation starts. If dly is less than 0.5, the laser is already on
          at t=0.
        '''
        
        self.wlen = wlen * NM2BOHR
        #self.tp = 
        self.ins = ins        # self.ins is in TW/cm^2.
        self.dur = dur * FS2AU
        self.cep = cep
        
        # Calculate electric field amplitde from intensity through the plane wave
        # formula I = 0.5 * c * e0 * |E0|^2 .
        self.eamp = np.sqrt(2 * self.ins * 1e16 / 3e8 / 8.8541878188e-12) * VPM2AU   # eamp is in a.u. of electric field
        self.aamp = self.eamp * LSPEED
        # amp is the amplitude of vector potential, not electric field.
        self.omg = 2 * np.pi * LSPEED / self.wlen
        # omg is angular frequency
        T_env = 4 * self.dur
        self.omg_env = 2 * np.pi / T_env
        # omg_env is the angular frequency that defines the envelope (cos(omg_env*t))^2.
        self.delay = dly * T_env/2
        self.t_on = self.delay - T_env/4
        self.t_off = self.delay + T_env/4

    #===========================================================


    #===========================================================
    def get_efield(self, t, unit='au'):
        '''
        Calculates electric field at time t.
        t :
          Time in the specified unit.
        unit :
          'au' for atomic unit of time, 'fs' for femtosecond, and error if given anything else.
        '''

        if unit == 'au':
            t_ = t
        elif unit == 'fs':
            t_ = t * FS2AU
        else:
            raise ValueError('Bad value for argument unit of field.get_efield.')
        
        if t_ >= self.t_on and t_ <= self.t_off:
            tt = t_ - self.delay
            E = self.eamp * \
                math.cos(self.omg_env*tt) * \
                math.cos(self.omg*tt-self.cep)
        else:
            E = 0.0
            
        return E
    #===========================================================

    
    #===========================================================
    def get_vecp(self, t, unit='au'):
        '''
        Calculates vector potential at time t.
        t :
          Time in the specified unit.
        unit :
          'au' for atomic unit of time, 'fs' for femtosecond, and error if given anything else.
        '''

        if unit == 'au':
            t_ = t
        elif unit == 'fs':
            t_ = t * FS2AU
        else:
            raise ValueError('Bad value for argument unit of field.get_vecp.')
        
        if t_ >= self.t_on and t_ <= self.t_off:
            tt = t_ - self.delay
            tt_on = self.t_on - self.delay
            w1 = self.omg
            w2 = 2*self.omg_env + self.omg
            w3 = 2*self.omg_env - self.omg
            A = -self.aamp * (math.sin(w1*tt-self.cep)/2/w1 +
                              math.sin(w2*tt-self.cep)/4/w2 +
                              math.sin(w3*tt+self.cep)/4/w3 -
                              math.sin(w1*tt_on-self.cep)/2/w1 -
                              math.sin(w2*tt_on-self.cep)/4/w2 -
                              math.sin(w3*tt_on+self.cep)/4/w3)
                              
        else:
            A = 0.0
            
        return A
    #===========================================================


    #===========================================================
    def print_field(self, prefix, tinit, tfinal, dt):

        dtf = dt * 1e-3
        nsteps = round((tfinal-tinit) / dtf)
    
        outname = prefix + EXT_FIELD
        t = tinit * FS2AU
        with open(outname, 'w') as outf:
            outf.write('# Max. intensity = %.6e W/cm^2\n' % (self.ins*1E12))
            outf.write('# Max. efield = %.6e a.u. = %.6e V/m\n' %
                       (self.eamp,self.eamp/VPM2AU))
            outf.write('# Central wavelength = %.6e bohr = %.3f nm\n' %
                       (self.wlen,self.wlen/NM2BOHR))
            outf.write('# FWHM pulse length = %.6e a.u. = %.3f fs\n' %
                       (self.dur,self.dur/FS2AU))
            outf.write('# Delay = %.6e a.u. = %.3f fs\n' % (self.delay,self.delay/FS2AU))
            outf.write('# CEP = %.6e rad\n' % self.cep)
            outf.write('#' + '-'*(6+1+11+3+17+1+17)+'\n')
            outf.write('#%6s %11s   %17s %17s\n' %
                       ('Step', 'time (fs)', 'E. field (a.u.)', 'Vec. pot. (a.u.)'))
            outf.write('#' + '-'*(6+1+11+3+17+1+17)+'\n')
            
            for i in range(nsteps):
                outf.write(' %6d %11.6f   %17.8e %17.8e\n' %
                           (i+1, t/FS2AU, self.get_efield(t), self.get_vecp(t)) )
                t += dtf * FS2AU
        return
    #===========================================================


    


class field_static:

    #===========================================================
    def __init__(self, ins, rampup, dly=0.0):
        '''
        ins :
          Peak intensity in TW/cm^2.
        rampup :
          The length of the ramp-up region in fs.
        dly :
          Delay of the start of the ramp-up region in fs. If dly is negative,
          the laser is already on at t=0.
        '''
        
        #self.wlen = wlen * NM2BOHR
        #self.tp = 
        self.ins = ins        # self.ins is in TW/cm^2.
        #self.dur = dur * FS2AU
        self.delay = dly * FS2AU
        self.rampup = rampup * FS2AU
        
        # Calculate electric field amplitde from intensity through the plane wave
        # formula I = 0.5 * c * e0 * |E0|^2 .
        self.omg_r = 2 * np.pi / (2*self.rampup)
        self.eamp = np.sqrt(2 * self.ins * 1e16 / 3e8 / 8.8541878188e-12) * VPM2AU   # eamp is in a.u. of electric field
        # amp is the amplitude of vector potential, not electric field.
    #===========================================================


    #===========================================================
    def get_efield(self, t, unit='au'):

        if unit == 'au':
            t_ = t
        elif unit == 'fs':
            t_ = t * FS2AU
        else:
            raise ValueError('Bad value for argument unit of field_static.get_efield.')
        
        if t_ >= self.delay and t_ < self.delay+self.rampup:
            tt = t_ - self.delay
            E = self.eamp/2 * (1 - math.cos(self.omg_r*tt))
        elif t_ >= self.delay+self.rampup:
            E = self.eamp
        else:
            E = 0.0
            
        return E
    #===========================================================


    #===========================================================
    def get_vecp(self, t, unit='au'):

        if unit == 'au':
            t_ = t
        elif unit == 'fs':
            t_ = t * FS2AU
        else:
            raise ValueError('Bad value for argument unit of field_static.get_efield.')

        if t_ >= self.delay and t_ < self.delay+self.rampup:
            tt = t_ - self.delay
            A = self.eamp/2 * (tt - 1/self.omg_r*math.sin(self.omg_r*tt))
        elif t_ >= self.delay+self.rampup:
            tt = t_ - self.delay
            A = self.eamp/2 * self.rampup + self.eamp * (t_ - (self.delay+self.rampup))
        else:
            A = 0.0

        return -A * LSPEED
    #===========================================================
        
        
    #===========================================================
    def print_field(self, prefix, tinit, tfinal, dt):

        dtf = dt * 1e-3
        nsteps = round((tfinal-tinit) / dtf)
    
        outname = prefix + EXT_FIELD
        t = tinit * FS2AU
        with open(outname, 'w') as outf:
            outf.write('# Static intensity = %.6e W/cm^2\n' % (self.ins*1E12))
            outf.write('# Static efield = %.6e a.u. = %.6e V/m\n' %
                       (self.eamp,self.eamp/VPM2AU))
            outf.write('# Ramp-up length = %.6e a.u. = %.3f fs\n' %
                       (self.rampup,self.rampup/FS2AU))
            outf.write('# Delay = %.6e a.u. = %.3f fs\n' % (self.delay,self.delay/FS2AU))
            outf.write('#' + '-'*(6+1+11+3+17+1+17)+'\n')
            outf.write('#%6s %11s   %17s %17s\n' %
                       ('Step', 'time (fs)', 'E. field (a.u.)', 'Vec. pot. (a.u.)'))
            outf.write('#' + '-'*(6+1+11+3+17+1+17)+'\n')
            
            for i in range(nsteps):
                outf.write(' %6d %11.6f   %17.8e %17.8e\n' %
                           (i+1, t/FS2AU, self.get_efield(t), self.get_vecp(t)) )
                t += dtf * FS2AU
        return
    #===========================================================
