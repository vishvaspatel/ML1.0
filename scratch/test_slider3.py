
import streamlit as st
if 'scrubber' not in st.session_state:
    st.session_state.scrubber = 0

if st.button('Step'):
    st.session_state.scrubber += 1

scrub = st.slider('Scrub', 0, 50, key='scrubber')
st.write('Scrubber:', st.session_state.scrubber)
