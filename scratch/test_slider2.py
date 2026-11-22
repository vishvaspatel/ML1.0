
import streamlit as st
if 'epoch' not in st.session_state:
    st.session_state.epoch = 0

if st.button('Step'):
    st.session_state.epoch += 1
    st.session_state.scrubber = st.session_state.epoch

def on_change():
    st.session_state.epoch = st.session_state.scrubber

scrub = st.slider('Scrub', 0, 50, value=st.session_state.epoch, key='scrubber', on_change=on_change)
st.write('Epoch:', st.session_state.epoch)
